"""Renderizador OpenGL 3.3 com moderngl: impostores instanciados, oclusão de ambiente, contorno e superamostragem."""
import moderngl
import numpy as np

from . import shaders as sh


def _pack(*columns):
    return np.concatenate([np.asarray(c, "f4").reshape(len(columns[0]), -1) for c in columns], axis=1).astype("f4").tobytes()


def _standalone():
    """Contexto fora da tela; EGL permite gerar imagens sem servidor gráfico."""
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception:
        return moderngl.create_standalone_context(require=330, backend="egl")


class Renderer:
    def __init__(self, ctx=None):
        self.ctx = ctx or _standalone()
        c = self.ctx
        self.p_sphere = c.program(sh.SPHERE_VS, sh.SPHERE_FS)
        self.p_cyl = c.program(sh.CYL_VS, sh.CYL_FS)
        self.p_mesh = c.program(sh.MESH_VS, sh.MESH_FS)
        self.p_line = c.program(sh.LINE_VS, sh.LINE_FS)
        self.p_post = c.program(sh.QUAD_VS, sh.POST_FS)
        self.p_copy = c.program(sh.QUAD_VS, sh.COPY_FS)
        self.quad = c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (0, 1)], "f4")
        faces = np.array([0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3], "i4")
        self.box, self.box_i = c.buffer(box.tobytes()), c.buffer(faces.tobytes())
        self.v_post = c.vertex_array(self.p_post, [(self.quad, "2f", "in_corner")])
        self.v_copy = c.vertex_array(self.p_copy, [(self.quad, "2f", "in_corner")])
        self.buffers, self.targets, self.size = {}, {}, None
        self.opaque, self.clear_items = [], []
        self.max_size = min(c.info["GL_MAX_TEXTURE_SIZE"], c.info["GL_MAX_VIEWPORT_DIMS"][0])

    @property
    def info(self):
        i = self.ctx.info
        return {"fabricante": i["GL_VENDOR"], "renderizador": i["GL_RENDERER"], "versão": i["GL_VERSION"]}

    def free_targets(self):
        """Devolve as texturas de desenho, que em telas grandes somam centenas de MB. São recriadas na próxima vez."""
        for t in self.targets.values():
            t.release()
        self.targets, self.size = {}, None

    def release(self):
        """Devolve tudo ao driver. Contextos do Qt compartilham objetos: fechar um visor não os apaga."""
        self.free_targets()
        for q in [*(i[0] for i in self.opaque + self.clear_items), self.v_post, self.v_copy, *self.buffers.values(), self.quad, self.box, self.box_i,
                  self.p_sphere, self.p_cyl, self.p_mesh, self.p_line, self.p_post, self.p_copy]:
            q.release()
        self.opaque, self.clear_items, self.buffers = [], [], {}

    # Envio de geometria ---------------------------------------------------------------------------

    def _buffer(self, name, data):
        """Reaproveita o buffer quando cabe: animações atualizam posições sem realocar."""
        b = self.buffers.get(name)
        if b is not None and b.size >= len(data):
            b.write(data)
            return b
        if b is not None:
            b.release()
        self.buffers[name] = self.ctx.buffer(data, dynamic=True)
        return self.buffers[name]

    def upload(self, scene):
        for vao, *_ in self.opaque + self.clear_items:
            vao.release()
        self.opaque, self.clear_items = [], []
        c = self.ctx
        solid = scene.sph_c[:, 3] > 0.995 if len(scene.sph_c) else np.zeros(0, bool)
        for name, pos, r, col, glow, dest in (
                ("s", scene.sph_pos[solid], scene.sph_r[solid], scene.sph_c[solid], 0.0, self.opaque),
                ("t", scene.sph_pos[~solid], scene.sph_r[~solid], scene.sph_c[~solid], 0.0, self.clear_items),
                ("h", scene.halo_pos, scene.halo_r, scene.halo_c, 1.0, self.clear_items)):
            if len(pos):
                b = self._buffer("sph" + name, _pack(pos, r, col, np.full(len(pos), glow, "f4")))
                vao = c.vertex_array(self.p_sphere, [(self.quad, "2f", "in_corner"), (b, "3f 1f 4f 1f/i", "i_pos", "i_radius", "i_color", "i_glow")])
                dest.append((vao, moderngl.TRIANGLE_STRIP, len(pos), 4, False))
        if len(scene.cyl):
            b = self._buffer("cyl", np.ascontiguousarray(scene.cyl, "f4").tobytes())
            vao = c.vertex_array(self.p_cyl, [(self.box, "3f", "in_box"), (b, "3f 3f 1f 4f 4f/i", "i_a", "i_b", "i_radius", "i_ca", "i_cb")], self.box_i)
            self.opaque.append((vao, moderngl.TRIANGLES, len(scene.cyl), 36, False))
        for k, m in enumerate(scene.meshes):
            if m is None or not len(m.faces):
                continue
            v = self._buffer(f"mv{k}", _pack(m.vertices, m.normals, m.colors))
            f = self._buffer(f"mf{k}", np.ascontiguousarray(m.faces, "i4").tobytes())
            vao = c.vertex_array(self.p_mesh, [(v, "3f 3f 4f", "in_pos", "in_normal", "in_color")], f)
            dest = self.clear_items if m.colors[:, 3].min() < 0.995 else self.opaque
            dest.append((vao, moderngl.TRIANGLES, 1, 3 * len(m.faces), dest is self.clear_items))
        for k, (pts, color) in enumerate(scene.lines):
            v = self._buffer(f"ln{k}", _pack(pts, np.tile(np.array(color, "f4"), (len(pts), 1))))
            self.opaque.append((c.vertex_array(self.p_line, [(v, "3f 4f", "in_pos", "in_color")]), moderngl.LINES, 1, len(pts), False))

    # Desenho --------------------------------------------------------------------------------------

    def _targets(self, w, h):
        if self.size == (w, h):
            return
        self.free_targets()
        c = self.ctx
        col, nor, dep, out = c.texture((w, h), 4), c.texture((w, h), 4), c.depth_texture((w, h)), c.texture((w, h), 4)
        dep.compare_func = ""
        for t in (col, nor, dep, out):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            t.repeat_x = t.repeat_y = False
        self.targets = dict(main=c.framebuffer([col, nor], dep), post=c.framebuffer([out]), clear=c.framebuffer([out], dep),
                            col=col, nor=nor, dep=dep, out=out)
        self.size = (w, h)

    def _uniforms(self, cam, style, aspect, line_scale):
        view, proj = cam.view().astype("f4"), cam.projection(aspect).astype("f4")
        key = np.array([-0.38, 0.62, 0.70])
        fill = np.array([0.75, 0.05, 0.55])
        fog = (cam.distance - 0.35 * cam.radius, cam.distance + 1.15 * cam.radius)
        for p in (self.p_sphere, self.p_cyl, self.p_mesh, self.p_line):
            for k, v in (("u_view", view.T.tobytes()), ("u_proj", proj.T.tobytes())):
                p[k].write(v)
            for k, v in (("u_ortho", cam.ortho), ("u_key", tuple(key / np.linalg.norm(key))), ("u_fill", tuple(fill / np.linalg.norm(fill))),
                         ("u_ambient", style.ambient), ("u_diffuse", style.diffuse), ("u_specular", style.specular), ("u_shininess", style.shininess),
                         ("u_fog", tuple(style.background)), ("u_fog_range", fog), ("u_fog_amount", style.fog), ("u_flat", style.flat)):
                if k in p:
                    p[k].value = v
        q = self.p_post
        q["u_proj"].write(proj.T.tobytes())
        q["u_inv_proj"].write(np.linalg.inv(proj.astype(float)).astype("f4").T.tobytes())
        q["u_px"].value = (1 / self.size[0], 1 / self.size[1])
        q["u_ao"].value = style.ao
        q["u_ao_radius"].value = 1.1
        q["u_outline"].value = style.outline
        q["u_outline_px"].value = max(1.0, line_scale)

    def render(self, target, w, h, cam, style, ss=2, transparent=False, line_scale=None):
        """Desenha em ``target`` (w×h) com superamostragem ss×ss."""
        c = self.ctx
        while ss > 1 and max(w, h) * ss > self.max_size:
            ss -= 1
        self._targets(w * ss, h * ss)
        t = self.targets
        self._uniforms(cam, style, w / h, (line_scale or 1.0) * ss)
        bg = (*style.background, 0.0 if transparent else 1.0)
        main = t["main"]
        main.use()
        c.viewport = (0, 0, w * ss, h * ss)
        c.disable(moderngl.BLEND | moderngl.CULL_FACE)
        c.enable(moderngl.DEPTH_TEST)
        c.depth_func = "<"
        main.depth_mask = True
        main.clear(*bg, depth=1.0)
        c.line_width = 1.0
        for vao, mode, inst, verts, _ in self.opaque:
            vao.render(mode, vertices=verts, instances=inst)
        t["post"].use()
        c.disable(moderngl.DEPTH_TEST)
        for k, n in enumerate(("col", "nor", "dep")):
            t[n].use(k)
        self.p_post["t_color"].value, self.p_post["t_normal"].value, self.p_post["t_depth"].value = 0, 1, 2
        self.v_post.render(moderngl.TRIANGLE_STRIP)
        if self.clear_items:
            f = t["clear"]
            f.use()
            f.depth_mask = False
            c.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            meshes = [i for i in self.clear_items if i[4]]
            # Faces de trás de todas as superfícies antes das da frente: ordem correta para lóbulos convexos.
            c.enable(moderngl.CULL_FACE)
            for side in ("front", "back"):
                c.cull_face = side
                for vao, mode, inst, verts, _ in meshes:
                    vao.render(mode, vertices=verts, instances=inst)
            c.disable(moderngl.CULL_FACE)
            for vao, mode, inst, verts, _ in (i for i in self.clear_items if not i[4]):
                vao.render(mode, vertices=verts, instances=inst)
            f.depth_mask = True
            c.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        target.use()
        c.viewport = (0, 0, w, h)
        t["out"].use(0)
        self.p_copy["t_color"].value, self.p_copy["u_n"].value = 0, ss
        self.v_copy.render(moderngl.TRIANGLE_STRIP)

    def image(self, w, h, cam, style, ss=3, transparent=False):
        """Imagem RGBA (h, w, 4), premultiplicada, com origem no canto superior esquerdo."""
        w, h = min(w, self.max_size), min(h, self.max_size)
        color, depth = self.ctx.renderbuffer((w, h), 4), self.ctx.depth_renderbuffer((w, h))
        fbo = self.ctx.framebuffer([color], depth)
        try:
            self.render(fbo, w, h, cam, style, ss, transparent, line_scale=h / 900)
            data = np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1].copy()
        finally:
            for q in (fbo, color, depth):       # soltar só o FBO deixaria os anexos na memória
                q.release()
            self.free_targets()
        return data


def pick(camera, coords, radii, x, y, w, h):
    """Índice do átomo sob o cursor (interseção raio–esfera exata), ou None."""
    if not len(coords):
        return None
    o, d = camera.ray(x, y, w, h)
    oc = o - coords
    b = oc @ d
    disc = b * b - np.einsum("ij,ij->i", oc, oc) + np.asarray(radii) ** 2
    t = np.where((disc >= 0) & (np.asarray(radii) > 0), -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    k = int(np.argmin(t))
    return k if np.isfinite(t[k]) else None

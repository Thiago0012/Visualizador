"""Shaders GLSL 3.30. Átomos e ligações são impostores: superfícies analíticas por pixel, com profundidade exata."""

COMMON = """
uniform mat4 u_view; uniform mat4 u_proj; uniform bool u_ortho; uniform vec3 u_key; uniform vec3 u_fill;
uniform float u_ambient; uniform float u_diffuse; uniform float u_specular; uniform float u_shininess;
uniform vec3 u_fog; uniform vec2 u_fog_range; uniform float u_fog_amount; uniform bool u_flat;
layout(location=0) out vec4 f_color; layout(location=1) out vec4 f_normal;
vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }
vec3 shade(vec3 base, vec3 n, vec3 v, float spec_scale){
    if (u_flat) return base;
    vec3 h = normalize(u_key + v);
    float kd = max(dot(n, u_key), 0.0), fd = max(dot(n, u_fill), 0.0);
    float sky = 0.5 + 0.5 * n.y;
    vec3 c = lin(base) * (u_ambient * mix(0.72, 1.0, sky) + u_diffuse * kd + 0.22 * u_diffuse * fd);
    c += vec3(u_specular * spec_scale * pow(max(dot(n, h), 0.0), u_shininess));
    c += lin(base) * 0.10 * pow(1.0 - max(dot(n, v), 0.0), 3.0);
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
vec3 fog(vec3 c, float z){ float t = clamp((-z - u_fog_range.x) / max(1e-4, u_fog_range.y - u_fog_range.x), 0.0, 1.0); return mix(c, u_fog, t * u_fog_amount); }
float depth(vec3 p){ vec4 c = u_proj * vec4(p, 1.0); return 0.5 * c.z / c.w + 0.5; }
"""

SPHERE_VS = """#version 330
uniform mat4 u_view; uniform mat4 u_proj; uniform bool u_ortho;
in vec2 in_corner; in vec3 i_pos; in float i_radius; in vec4 i_color; in float i_glow;
out vec3 v_center; out vec3 v_point; flat out float v_r; flat out vec4 v_color; flat out float v_glow;
void main(){
    vec3 c = (u_view * vec4(i_pos, 1.0)).xyz;
    vec3 dir = u_ortho ? vec3(0,0,1) : normalize(-c);
    vec3 r = normalize(cross(abs(dir.y) > 0.99 ? vec3(1,0,0) : vec3(0,1,0), dir)), u = cross(dir, r);
    float d = length(c), grow = u_ortho ? 1.0 : d / sqrt(max(d*d - i_radius*i_radius, 1e-6));
    vec3 p = c + (r * in_corner.x + u * in_corner.y) * i_radius * grow * 1.02;
    v_center = c; v_point = p; v_r = i_radius; v_color = i_color; v_glow = i_glow;
    gl_Position = u_proj * vec4(p, 1.0);
}"""

SPHERE_FS = "#version 330\n" + COMMON + """
in vec3 v_center; in vec3 v_point; flat in float v_r; flat in vec4 v_color; flat in float v_glow;
void main(){
    vec3 o = u_ortho ? vec3(v_point.xy, 0.0) : vec3(0.0), d = u_ortho ? vec3(0,0,-1) : normalize(v_point);
    vec3 oc = o - v_center; float b = dot(oc, d), c = dot(oc, oc) - v_r*v_r, h = b*b - c;
    if (h < 0.0) discard;
    vec3 p = o + d * (-b - sqrt(h)); vec3 n = (p - v_center) / v_r;
    gl_FragDepth = clamp(depth(p), 0.0, 1.0);
    vec3 col = v_glow > 0.5 ? v_color.rgb : shade(v_color.rgb, n, -d, 1.0);
    f_color = vec4(fog(col, p.z) * v_color.a, v_color.a); f_normal = vec4(n * 0.5 + 0.5, v_glow > 0.5 ? 0.0 : 1.0);
}"""

CYL_VS = """#version 330
uniform mat4 u_view; uniform mat4 u_proj; uniform bool u_ortho;
in vec3 in_box; in vec3 i_a; in vec3 i_b; in float i_radius; in vec4 i_ca; in vec4 i_cb;
flat out vec3 v_a; flat out vec3 v_b; flat out float v_r; flat out vec4 v_ca; flat out vec4 v_cb; out vec3 v_p;
void main(){
    vec3 a = (u_view * vec4(i_a, 1.0)).xyz, b = (u_view * vec4(i_b, 1.0)).xyz;
    vec3 w = normalize(b - a), u = normalize(cross(w, abs(w.z) < 0.9 ? vec3(0,0,1) : vec3(1,0,0))), v = cross(w, u);
    vec3 p = mix(a, b, in_box.z) + (u * in_box.x + v * in_box.y) * i_radius * 1.05 + w * (in_box.z * 2.0 - 1.0) * i_radius * 0.02;
    v_a = a; v_b = b; v_r = i_radius; v_ca = i_ca; v_cb = i_cb; v_p = p; gl_Position = u_proj * vec4(p, 1.0);
}"""

CYL_FS = "#version 330\n" + COMMON + """
flat in vec3 v_a; flat in vec3 v_b; flat in float v_r; flat in vec4 v_ca; flat in vec4 v_cb; in vec3 v_p;
void main(){
    vec3 o = u_ortho ? vec3(v_p.xy, 0.0) : vec3(0.0), d = u_ortho ? vec3(0,0,-1) : normalize(v_p);
    vec3 ba = v_b - v_a, oc = o - v_a; float baba = dot(ba, ba), bard = dot(ba, d), baoc = dot(ba, oc);
    float k2 = baba - bard*bard, k1 = baba*dot(oc, d) - baoc*bard, k0 = baba*dot(oc, oc) - baoc*baoc - v_r*v_r*baba;
    float h = k1*k1 - k2*k0; vec3 p, n; float y = -1.0;
    if (h >= 0.0 && k2 > 1e-9) { float t = (-k1 - sqrt(h)) / k2; y = baoc + t*bard; if (y > 0.0 && y < baba) { p = o + t*d; n = (oc + t*d - ba*y/baba) / v_r; } else y = -1.0; }
    if (y < 0.0) {  // tampas planas
        float t = 1e30; bool ok = false;
        for (int k = 0; k < 2; k++) { vec3 c = k == 0 ? v_a : v_b; vec3 m = normalize(ba) * (k == 0 ? -1.0 : 1.0); float dn = dot(d, m); if (dn < -1e-6) { float q = dot(c - o, m) / dn; vec3 x = o + q*d; if (length(x - c) <= v_r && q < t) { t = q; p = x; n = m; y = k == 0 ? 0.0 : baba; ok = true; } } }
        if (!ok) discard;
    }
    vec4 base = y < 0.5*baba ? v_ca : v_cb;
    gl_FragDepth = clamp(depth(p), 0.0, 1.0);
    f_color = vec4(fog(shade(base.rgb, n, -d, 0.8), p.z) * base.a, base.a); f_normal = vec4(n * 0.5 + 0.5, 1.0);
}"""

MESH_VS = """#version 330
uniform mat4 u_view; uniform mat4 u_proj;
in vec3 in_pos; in vec3 in_normal; in vec4 in_color;
out vec3 v_p; out vec3 v_n; out vec4 v_color;
void main(){ vec4 p = u_view * vec4(in_pos, 1.0); v_p = p.xyz; v_n = mat3(u_view) * in_normal; v_color = in_color; gl_Position = u_proj * p; }"""

MESH_FS = "#version 330\n" + COMMON + """
in vec3 v_p; in vec3 v_n; in vec4 v_color;
void main(){
    vec3 v = u_ortho ? vec3(0,0,1) : normalize(-v_p), n = normalize(v_n); if (dot(n, v) < 0.0) n = -n;
    float a = v_color.a; if (a < 0.995) a = mix(a, min(1.0, a + 0.35 * smoothstep(0.0, 0.2, a)), pow(1.0 - abs(dot(n, v)), 2.0));
    f_color = vec4(fog(shade(v_color.rgb, n, v, 0.7), v_p.z) * a, a); f_normal = vec4(n * 0.5 + 0.5, 1.0);
}"""

LINE_VS = """#version 330
uniform mat4 u_view; uniform mat4 u_proj; in vec3 in_pos; in vec4 in_color; out vec4 v_color; out float v_z;
void main(){ vec4 p = u_view * vec4(in_pos, 1.0); v_z = p.z; v_color = in_color; gl_Position = u_proj * p; }"""

LINE_FS = """#version 330
in vec4 v_color; in float v_z; uniform vec3 u_fog; uniform vec2 u_fog_range; uniform float u_fog_amount;
layout(location=0) out vec4 f_color; layout(location=1) out vec4 f_normal;
void main(){ float t = clamp((-v_z - u_fog_range.x) / max(1e-4, u_fog_range.y - u_fog_range.x), 0.0, 1.0);
  f_color = vec4(mix(v_color.rgb, u_fog, t * u_fog_amount), v_color.a); f_normal = vec4(0.5,0.5,0.5,0.0); }"""

QUAD_VS = """#version 330
in vec2 in_corner; out vec2 v_uv; void main(){ v_uv = in_corner * 0.5 + 0.5; gl_Position = vec4(in_corner, 0.0, 1.0); }"""

# Oclusão de ambiente em espaço de tela e contorno por descontinuidade de profundidade.
POST_FS = """#version 330
uniform sampler2D t_color; uniform sampler2D t_normal; uniform sampler2D t_depth;
uniform mat4 u_inv_proj; uniform mat4 u_proj; uniform vec2 u_px; uniform float u_ao; uniform float u_ao_radius; uniform float u_outline; uniform float u_outline_px;
in vec2 v_uv; out vec4 f_color;
vec3 pos(vec2 uv){ vec4 p = u_inv_proj * vec4(uv * 2.0 - 1.0, texture(t_depth, uv).r * 2.0 - 1.0, 1.0); return p.xyz / p.w; }
float rnd(vec2 c){ return fract(52.9829189 * fract(dot(c, vec2(0.06711056, 0.00583715)))); }
void main(){
    vec4 c = texture(t_color, v_uv); float d = texture(t_depth, v_uv).r; vec4 nt = texture(t_normal, v_uv);
    if (u_ao > 0.0 && d < 1.0 && nt.a > 0.5) {
        vec3 p = pos(v_uv), n = normalize(nt.xyz * 2.0 - 1.0); float occ = 0.0, ang = rnd(gl_FragCoord.xy) * 6.2831853;
        vec4 e = u_proj * vec4(p + vec3(u_ao_radius, 0, 0), 1.0); float rad = abs(e.x / e.w * 0.5 + 0.5 - v_uv.x);
        for (int i = 0; i < 20; i++) {
            float r = sqrt((float(i) + 0.5) / 20.0) * rad, a = ang + float(i) * 2.3999632;
            vec2 uv = v_uv + vec2(cos(a), sin(a) * u_px.y / u_px.x) * r;
            vec3 v = pos(uv) - p; float l = length(v);
            occ += max(0.0, dot(n, v / max(l, 1e-5)) - 0.12) * smoothstep(1.0, 0.25, l / u_ao_radius);
        }
        c.rgb *= mix(1.0, 1.0 - min(1.0, occ / 20.0 * 2.6), u_ao);
    }
    if (u_outline > 0.0) {
        float z = pos(v_uv).z, m = 0.0; bool bg = d >= 1.0;
        for (int i = 0; i < 8; i++) { float a = float(i) * 0.7853982; vec2 uv = v_uv + vec2(cos(a), sin(a)) * u_px * u_outline_px; float q = texture(t_depth, uv).r;
            if (bg) { if (q < 1.0 && texture(t_normal, uv).a > 0.5) m += 1.0; } else if (nt.a > 0.5 && pos(uv).z - z > 0.35) m += 1.0; }
        float k = u_outline * smoothstep(0.0, 4.0, m); c = vec4(mix(c.rgb, vec3(0.07, 0.09, 0.13), k), max(c.a, k));
    }
    f_color = vec4(c.rgb * c.a, c.a);
}"""

COPY_FS = """#version 330
uniform sampler2D t_color; uniform int u_n; in vec2 v_uv; out vec4 f_color;
void main(){ ivec2 b = ivec2(gl_FragCoord.xy) * u_n; vec4 s = vec4(0.0);
  for (int i = 0; i < u_n; i++) for (int j = 0; j < u_n; j++) s += texelFetch(t_color, b + ivec2(i, j), 0);
  s /= float(u_n * u_n); f_color = s; }"""

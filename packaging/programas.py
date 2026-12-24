"""Baixa os programas de uma lista, confere o SHA-256 e extrai só o que o LQCViw usa. Uso: programas.py LISTA DESTINO"""
import hashlib
import io
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import zstandard

# No Windows, os programas usam uma geração das bibliotecas do GCC diferente da que vem com o PySCF, e o Windows reaproveita pelo nome a que for carregada
# primeiro. Com outro nome, do mesmo tamanho, cada parte acha a sua.
GCC = {f"lib{n}.dll": f"lqc{n}.dll" for n in ("gcc_s_seh-1", "gfortran-5", "gomp-1", "quadmath-0", "winpthread-1")}


def renamed(data):
    for a, b in GCC.items():
        data = data.replace(a.encode() + b"\0", b.encode() + b"\0")
    return data


out = Path(sys.argv[2])
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if line.startswith("#") or not line.strip():
        continue
    url, digest, *kind = line.split()
    data = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"SHA-256 diferente: {url}")
    name = url.rsplit("/", 1)[1]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for part in z.namelist():
            if not part.endswith(".tar.zst"):
                continue
            with tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(io.BytesIO(z.read(part))).read())) as t:
                for m in t:
                    p = Path(m.name)
                    if p.parts[0] == "lib" and len(p.parts) == 2 and ".so" in p.name and (m.isfile() or m.issym() and "/" not in m.linkname) or p.parts == ("bin", "xtb"):
                        dest = out / p
                        if m.issym():
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.symlink_to(m.linkname)
                            continue
                    elif not m.isfile():
                        continue
                    elif p.parts[:2] == ("Library", "bin") and (p.suffix.lower() == ".dll" or p.name == "xtb.exe"):
                        dest = out / (kind[0] if kind else "bin") / GCC.get(p.name, p.name)
                    elif p.parts[:3] == ("Library", "share", "xtb"):
                        dest = out.joinpath(*p.parts[1:])
                    elif p.parts[:2] == ("share", "xtb"):
                        dest = out / p
                    elif part.startswith("info") and "licenses" in p.parts:
                        dest = out / "licencas" / name.rsplit("-", 2)[0] / p.name
                    else:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(renamed(t.extractfile(m).read()))
                    if p.parts == ("bin", "xtb"):
                        dest.chmod(0o755)

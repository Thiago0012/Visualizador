# Componentes de terceiros

A licença do LQCViw ainda será definida pelo Laboratório de Química Computacional. Até lá, não redistribua o programa fora do grupo.

## Bibliotecas incluídas nos pacotes

O texto completo de cada licença acompanha a biblioteca, em `lib/<nome>-<versão>.dist-info`, dentro de `/opt/lqcviw` no Ubuntu ou da pasta de instalação no Windows. As versões exatas estão em [bibliotecas-python.txt](licencas/bibliotecas-python.txt).

| Biblioteca | Licença | Uso |
|---|---|---|
| Qt 6, PySide6 Essentials, shiboken6 | LGPL-3.0 (também GPL) | Interface. Bibliotecas dinâmicas, substituíveis em `lib/PySide6` |
| Python 3.12 (python-build-standalone) | PSF-2.0; inclui OpenSSL, SQLite, zlib e outras, com licenças próprias | Interpretador |
| NumPy, SciPy, scikit-image, NetworkX, h5py, lazy-loader, tifffile | BSD-3-Clause | Cálculo numérico, isosuperfícies, grafos |
| moderngl, glcontext | MIT | Acesso ao OpenGL |
| RDKit | BSD-3-Clause | SMILES, MMFF94, UFF, ETKDG |
| cclib | BSD-3-Clause | Leitura de programas sem leitor próprio |
| PySCF | Apache-2.0 | HF, DFT e potencial eletrostático |
| pyscf-dispersion | Apache-2.0; inclui s-dftd3 e dftd4 (LGPL-3.0-or-later) como bibliotecas compartilhadas | Dispersão D3(BJ) e D4 |
| pyscf-properties | Apache-2.0 | Blindagens de RMN (GIAO), com ajustes do LQCViw |
| chemfiles | BSD-3-Clause | Trajetórias binárias de dinâmica |
| spglib | BSD-3-Clause | Grupo espacial e células padrão |
| typing_extensions | PSF-2.0 | Exigido pelo spglib |
| geomeTRIC | BSD-3-Clause | Otimização e estado de transição |
| ASE | LGPL-2.1 ou posterior | CIF com simetria e NEB |
| Pillow | MIT-CMU | Imagens |
| imageio, imageio-ffmpeg | BSD-2-Clause | Animações. No Ubuntu, usa-se o ffmpeg do sistema. No Windows, veja abaixo |
| periodictable | Domínio público | Dependência do cclib |
| pyparsing, six, setuptools, packaging | MIT; BSD ou Apache-2.0 | Dependências |

A redistribuição pública do pacote deverá cumprir as condições da LGPL para Qt, PySide6, ASE, s-dftd3 e dftd4: informar o uso, incluir a licença, oferecer o código-fonte correspondente e permitir a substituição das bibliotecas.

## Programas que acompanham os instaladores

São programas e bibliotecas à parte. O xTB e as bibliotecas de que ele depende vão nos dois instaladores; os demais, só no de Windows. A única alteração, no Windows, é o nome das bibliotecas do GCC, para não se confundirem com as do PySCF. As licenças acompanham cada um em `python/Library/licencas` (Windows) ou `/opt/lqcviw/programas/licencas` (Ubuntu), e a origem exata de cada arquivo está em [programas-windows.txt](licencas/programas-windows.txt) e [programas-ubuntu.txt](licencas/programas-ubuntu.txt).

| Componente | Licença | Uso |
|---|---|---|
| xTB, tblite, s-dftd3, dftd4 (conda-forge) | LGPL-3.0-or-later | Cálculos com GFN-xTB e dispersão |
| mctc-lib, multicharge, toml-f, jonquil | Apache-2.0 (algumas também MIT) | Dependências do xTB |
| Mesa (llvmpipe), SPIRV-Tools, zlib, zstd (conda-forge) | MIT; Apache-2.0; Zlib; BSD-3-Clause | Desenho 3D pelo processador (Windows) |
| OpenBLAS, LAPACK | BSD-3-Clause | Álgebra linear |
| Bibliotecas do GCC (libgfortran, libgomp, libgcc) e winpthreads (Windows) | GPL-3.0 com exceção de runtime; MIT | Execução dos programas acima |
| ffmpeg, do pacote imageio-ffmpeg | GPL-3.0; código-fonte em https://ffmpeg.org e https://www.gyan.dev/ffmpeg/builds | Animações em MP4, executado como programa separado |
| Fontes Inter e DejaVu Sans Mono | OFL-1.1; licença Bitstream Vera | Interface |

## Programas externos, não incluídos

CREST (LGPL-3.0), ORCA (licença acadêmica própria) e Gaussian (comercial). O LQCViw apenas os executa, quando instalados por quem usa.

## Dados

- Massas atômicas da IUPAC; raios covalentes de Cordero et al. (2008); raios de van der Waals de Bondi (1964) e Alvarez (2013).
- Exemplos: ver `exemplos/ORIGEM.md`, na pasta do programa instalado.

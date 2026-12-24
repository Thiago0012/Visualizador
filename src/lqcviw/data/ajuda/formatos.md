# Formatos de arquivo

O formato é reconhecido pelo conteúdo e não pela extensão. Todos os formatos de texto também abrem compactados (.gz, .bz2, .xz). O arquivo original nunca é alterado.

**Validado**: conferido com arquivos reais do programa, com comparação numérica. **Verificado**: conferido com exemplos do formato, sem corpus amplo.

## Programas de química molecular

| Programa ou formato | O que é lido | Estado |
|---|---|---|
| ORCA 3 a 6 (.out) | Geometrias, energias, SCF, convergência, cargas, ordens de ligação, orbitais, frequências, IR, Raman, TD-DFT, ECD, RMN, J, termoquímica, varreduras, NEB, IRC, NBO, diagnóstico | Validado |
| ORCA (.hess, .inp) | Hessiana e modos; geometria de entrada, cartesiana ou em coordenadas internas com `%paras` | Validado |
| ORCA 6 em diante, JSON do `orca_2json` | Função de onda, estados excitados, cargas, RMN, RPE, campo zero, gradiente de campo elétrico, LED, polarizabilidade, frequências | Validado com 71 arquivos do ORCA |
| ORCA (.gbw) | Convertido por `orca_2mkl`, se o ORCA estiver instalado, depois do seu sim | Conversor simulado; **não testado com o ORCA** |
| Gaussian 03 a 16 (.log) | Como no ORCA, com IRC, varredura relaxada e rígida, várias etapas ligadas por Link1 | Validado |
| Gaussian (.fchk, .gjf, .com) | Função de onda; geometria de entrada, cartesiana ou em matriz Z. Uma entrada com `geom=check` não traz a geometria | Validado |
| Gaussian (.chk) | Convertido por `formchk`, se o Gaussian estiver instalado, depois do seu sim | Conversor simulado; **não testado com o Gaussian** |
| xTB (.out e arquivos ao lado) | Energia, otimização, varredura, cargas, Wiberg, frequências, termoquímica | Validado |
| CREST | Ensemble, energias, confôrmeros | Validado |
| MOPAC (.out, .aux, .arc, .mop) | Geometrias, calor de formação, cargas, ordens, frequências; orbitais desenhados a partir do .aux | Validado (MOPAC 22) |
| PySCF (.lqcres do LQCViw; chkfile) | Tudo o que o cálculo gravou; função de onda do chkfile | Validado |
| NWChem, Psi4 | Geometrias, energias, frequências, transições; orbitais em 3D quando a saída imprime a base e os coeficientes | Validado: cargas de Mulliken recalculadas iguais às impressas |
| GAMESS, Firefly, GAMESS-UK, Q-Chem, OpenMolcas | O mesmo, com o apoio do cclib | Validado do mesmo modo |
| Q-Chem (`rpath`) e Psi4 (`opt_type irc`) | IRC, com a geometria e a energia de cada ponto, nos sentidos presentes no arquivo | Validado com uma saída real de cada |
| GAMESS (.dat) | Geometrias, energias, gradiente, Hessiana, frequências, IR e orbitais ocupados do bloco WFN | Validado contra a saída (.log) |
| Molpro (.out, .xml) | Geometrias, energias, funcional, orbitais, frequências; em 3D até a versão 2012, que imprime todos os coeficientes | Validado |
| Turbomole (pasta com control) | Otimização, energias, orbitais em 3D, estados excitados, frequências e IR. Abra a pasta ou qualquer um dos arquivos | Validado: ortonormalidade e valores do aoforce |
| ADF, Jaguar, DALTON e outros | Geometrias, energias, orbitais (energias), frequências, transições, com o apoio do cclib | Verificado |
| Entradas de GAMESS, Q-Chem, Psi4, Molpro, OpenMolcas, NWChem, Jaguar, ADF, DALTON, CFOUR e GAMESS-UK | Geometria cartesiana ou matriz Z com variáveis, carga, multiplicidade, método e base. No GAMESS, os átomos únicos são completados pelo grupo pontual | Validado contra as saídas (CFOUR: verificado) |

Nas saídas de texto, os orbitais em 3D exigem que o programa tenha impresso a base e os coeficientes: no Psi4 use `print_basis` e `print_mos`; no Q-Chem, `print_general_basis` e `print_orbitals`; no NWChem, `print "final vectors" "final vectors analysis"`. O LQCViw só aceita os orbitais quando eles saem ortonormais.

## Funções de onda e campos

| Formato | O que é lido | Estado |
|---|---|---|
| Molden | Geometria, base, orbitais, frequências | Validado (ORCA, PySCF) |
| WFN, WFX | Função de onda; leitura e escrita (WFX) | Validado: densidade igual à do cálculo de origem |
| MWFN (Multiwfn) | Função de onda | Verificado pela especificação, sem arquivo do Multiwfn |
| CUBE | Um ou vários campos, grade oblíqua; leitura e escrita | Validado |
| OpenDX (.dx) | Grade do APBS e semelhantes, importada no painel Superfícies sobre a estrutura aberta | Validado (APBS) |
| XSF (XCrySDen) | Estruturas, trajetórias e grades | Verificado |

## Sólidos

| Programa | O que é lido | Estado |
|---|---|---|
| VASP: POSCAR, CONTCAR, XDATCAR | Estruturas e trajetória | Validado |
| VASP: OUTCAR, vasprun.xml | Geometrias, energias, SCF, constantes elásticas; DOS projetada e bandas (vasprun). Um cálculo interrompido abre até o último passo completo | Validado |
| VASP: DOSCAR, EIGENVAL | DOS projetada; bandas, com rótulos do KPOINTS. A geometria vem do CONTCAR, POSCAR, vasprun.xml ou OUTCAR da pasta | Verificado contra o pymatgen e o ASE |
| VASP: CHGCAR, PARCHG, ELFCAR, LOCPOT | Campos volumétricos | CHGCAR validado; os outros verificados |
| Quantum ESPRESSO | pw.x (saída e entrada), bands.x, dos.x, projwfc.x, ph.x (.dyn), matdyn.x e dynmat.x | Validado (7.6) |
| SIESTA | Saída, .fdf, .XV, .bands, .EIG, .DOS, .PDOS | Validado (5.4) |
| CP2K | Saída, entrada, trajetória e .pdos | Validado (geometria, energia e PDOS) |
| ABINIT | .abo e .log das versões 6 a 10, .abi, _EIG e NetCDF: GSR, HIST (trajetória), DEN e POT (densidade e potencial), PHBST e PHDOS (fônons), SIGRES (GW) | Validado: a densidade integra o número de elétrons |
| FHI-aims | Saída, geometry.in | Verificado com saídas reais |
| Wannier90 (.wout) | Estrutura, centros (marcados com X) e espalhamentos | Verificado com duas saídas reais |
| DFTB+ | detailed.out com band.out, .gen, .hsd | Validado |
| Elk | elk.in, GEOMETRY.OUT, BAND.OUT, TDOS.OUT com PDOS | Validado (9.2) |
| phonopy | band.yaml, mesh.yaml, qpoints.yaml | Validado |
| CASTEP, GPAW, CRYSTAL (fort.34), WIEN2k (.struct), Materials Studio (.xsd) e outros | Estruturas e, quando há, energias, por meio do ASE | Verificado em parte |

## Estruturas, trajetórias e espectros

| Formato | O que é lido | Estado |
|---|---|---|
| ADTS com PySCF (.adts, .zip, pasta) | Mínimos, selas, rotas, IRC, energias, termoquímica, frequências, modos, cargas, orbitais, situação de cada conexão | Validado (0.1.0.dev0) |
| ADTS com PySCF (.out, _caminhos.html, _rotaN.log, _rotaN_trj.xyz, .inp) | O que cada arquivo contém: do relatório completo à geometria de partida | Validado (0.1.0.dev0) |
| ADTS antigo (network.json) | Mínimos, selas, rotas, ramos de descida, proveniência, manifesto | Verificado com rede sintética do próprio ADTS |
| XYZ, extXYZ, multi-XYZ | Estruturas, trajetórias, célula, energia com unidade reconhecida | Validado |
| Caminhos em XYZ do ORCA (`_MEP_trj.xyz`, `_IRC_Full_trj.xyz`, `_trj.xyz`, `.allxyz`) e do xTB (`xtbscan.log`, `xtbopt.log`) | NEB, IRC, varredura ou otimização, conforme o nome do arquivo, com a energia de cada ponto | Validado (`_trj.xyz`, xTB); verificado (demais) |
| MOL, SDF (V2000, V3000), MOL2 | Estruturas, ligações, cargas | Validado (MOL, SDF); verificado (MOL2) |
| PDB, mmCIF, PQR, GRO | Estruturas, resíduos, conformações alternativas, estrutura secundária, elipsoides térmicos (ANISOU e fator B), cargas (PQR) | Verificado |
| CIF | Célula, operações de simetria, ocupação, elipsoides térmicos | Validado |
| CML, Chemical JSON, QCSchema, CDXML (ChemDraw), Tinker | Estruturas, ligações e os resultados que houver. O CDXML plano ganha coordenadas 3D estimadas | Verificado |
| SMILES, InChI (.smi, .inchi) | Estrutura 3D gerada pelo RDKit | Verificado |
| DCD, XTC, TRR, NetCDF (Amber), TNG, .traj e .db do ASE | Posições, célula e tempo; elementos vêm da estrutura indicada, quando faltam | Validado; TNG verificado |
| Amber: mdcrd, inpcrd, rst7 | Trajetória e coordenadas, com célula e velocidades | Validado contra o MDAnalysis |
| CHARMM (.crd), NAMD (.coor), GROMOS (.trc, .cnf), Desmond (.dms) | Coordenadas, célula, resíduos | Validado contra o MDAnalysis |
| DL_POLY: CONFIG, HISTORY | Estrutura e trajetória, com célula, tempo e massas do FIELD | Validado contra o MDAnalysis |
| H5MD, HDF5 do MDTraj | Trajetória, célula, tempo | H5MD validado; MDTraj verificado |
| GROMACS: GRO, TPR | Estrutura, célula, resíduos. TPR até o GROMACS 2024 | Verificado |
| PSF, PRMTOP | Elementos e resíduos para uma trajetória | Verificado |
| LAMMPS: dump, data | Trajetória e estrutura, em qualquer coluna de posição e em célula inclinada. Veja abaixo como os elementos são identificados | Validado contra o MDAnalysis e o ASE |
| MARTINI e outros modelos de grão grosso | As partículas aparecem como X, sem elemento | Verificado |
| JCAMP-DX, inclusive comprimido; CSV, TXT | Espectro experimental | Verificado |
| PLUMED (HILLS, COLVAR); lista de janelas do WHAM | Superfície de energia livre, em **Análise, Dinâmica e energia livre** | Validado (2.9) |
| LOBSTER (COHPCAR, COOPCAR, COBICAR; ICOHPLIST, ICOOPLIST, ICOBILIST; DOSCAR.lobster) | Curvas por par de átomos e por orbital, valores integrados, DOS projetada. A geometria vem do POSCAR ou CONTCAR da mesma pasta | Validado (COHP e COOP); experimental (listas e DOSCAR) |
| CSV, TSV, XVG, .dat, .gnu, log do LAMMPS | Qualquer tabela de números, em gráfico | Verificado |

### Elementos em arquivos do LAMMPS

O LAMMPS numera os tipos de átomo e, por padrão, não escreve o elemento. O LQCViw procura nesta ordem: a coluna `element` ou `mass` do dump, a seção `Masses` de um arquivo de dados e os comandos `mass`, `pair_coeff` e `dump_modify element` de um script na mesma pasta. Se nada for encontrado, uma janela pergunta o elemento de cada tipo e a resposta fica guardada para esse arquivo. Para nunca precisar responder, use no script `dump_modify ID element Ga As` com a coluna `element`.

### O que não abre

GSD, TRZ e EDR (para o EDR, converta com `gmx energy`); TPR do GROMACS 2025 em diante (converta com `gmx editconf`); saída do CRYSTAL, que não foi testada; arquivos de reinício e checkpoint, que são binários internos de cada programa.

## Vários arquivos e pastas

**Arquivos, Abrir pasta de resultados** procura na pasta e nas subpastas os arquivos que o LQCViw reconhece e mostra uma lista com o formato de cada um. Soltar uma pasta na janela faz o mesmo. Alguns programas separam os dados: as bandas, a DOS e a geometria são procuradas na mesma pasta, e o painel Resumo diz de onde vieram.

**Arquivos, Abrir cálculo completo** lê vários arquivos e pastas como um cálculo só, em qualquer formato desta lista e de programas diferentes. São reconhecidos:

| Conjunto | O que é juntado |
|---|---|
| NEB | Energias da saída com as geometrias da trajetória, ou uma pasta ou arquivo numerado por imagem; mais reagente, produto e estado de transição |
| IRC | Sentido direto e inverso, quando os dois partem da mesma sela |
| Varredura e confôrmeros | Pastas ou arquivos numerados, um por ponto |
| Otimização e frequências | Dados da mesma geometria em arquivos separados: vibrações, orbitais, cargas, espectros |
| ADTS | O .adts com o relatório, as rotas e os pontos da mesma busca |

Limites: 400 arquivos, 400 MB por arquivo, 1,5 GB no total e quatro níveis de subpastas. O conjunto salvo (.lqcconj) guarda só a lista de arquivos.

## Exportação

Estruturas em XYZ, MOL, SDF, PDB, CIF, POSCAR e coord. Campos em CUBE. Função de onda em Molden e WFX (menu Arquivos). Imagens em PNG, com fundo transparente opcional, e TIFF; a fórmula 2D também em SVG e PDF. Gráficos em SVG, PDF, PNG e CSV. Animações em MP4, GIF e sequência de PNG. Tabelas em CSV.

## Arquivos incompletos

Um cálculo interrompido é aberto até onde foi escrito, e o painel Diagnóstico diz o que faltou. Um valor ausente aparece como "—". Nada é preenchido.

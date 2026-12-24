# Testes e desempenho

Medidas em 21/12/2026, em uma máquina Linux na nuvem com 4 núcleos, Ubuntu 24.04, Python 3.12, **sem placa de vídeo** (OpenGL por software, llvmpipe). Para repetir: `python tools/desempenho.py docs/desempenho.json`.

## Testes automáticos

| Arquivo | O que confere |
|---|---|
| `test_estruturas.py`, `test_leitores.py` | Formatos, ligações, comparação com o cclib, arquivos cortados e corrompidos |
| `test_ciencia.py` | Espectros, termoquímica, função de onda, QTAIM, NCI, DOS, dinâmica, cristais |
| `test_formatos.py` | Funções de onda, entradas, Turbomole, orbitais de saídas de texto, comparados com os programas de origem |
| `test_propriedades.py` | RPE, hiperpolarizabilidade, VCD, IR e Raman do FCHK, constantes elásticas, interação entre fragmentos, raios X, difração |
| `test_editor_projeto.py` | Editor, projetos, sessão, entradas de cálculo, Slurm, ADTS antigo |
| `test_caminhos.py` | IRC, NEB, varreduras e otimizações de vários programas, mapa 3D, IRC do Q-Chem e do Psi4 |
| `test_adts.py` | Busca do ADTS com PySCF: cada tipo de arquivo, busca parcial, arquivo cortado, rotas, barreiras, mapa 3D |
| `test_conjunto.py` | Vários arquivos lidos como um cálculo só: NEB, IRC, otimização com frequências, varredura, ADTS, arquivos de outra molécula, salvar e reabrir |
| `test_lammps.py` | Dump e arquivo de dados do LAMMPS, identificação dos elementos, ligações em células grandes |
| `test_programas.py` | Arquivos que os programas gravam por padrão: dinâmica clássica, ABINIT, VASP interrompido, Wannier90, entradas em matriz Z |
| `test_motores.py` | Execução real de xTB e PySCF, IRC, NEB, TD-DFT e RMN, falha, cancelamento, tempo limite, programa ausente |
| `test_visual.py` | Os 29 esquemas visuais, fórmula 2D, natureza do ponto estacionário, grupo pontual, inércia, isótopos |
| `test_render.py` | Posição dos átomos na imagem e memória estável |
| `test_interface.py` | A janela real: todos os menus, painéis e controles com 24 arquivos |

São 715 testes. Um é ignorado quando o arquivo de NBO periódico não está presente. Parte dos testes usa um corpus maior, apontado por `LQCVIW_CORPUS`; sem ele, esses testes são ignorados e isso aparece no resultado.

A verificação automática no GitHub repete os testes que não dependem do corpus maior, constrói os pacotes e os instala em Ubuntu 24.04, 26.04 e 26.10 limpos e em um Windows Server 2025, onde abre os exemplos do menu, desenha os esquemas visuais e executa xTB e PySCF. No Windows, os testes do código e da janela rodam com o Python e as bibliotecas do próprio instalador, em uma pasta com espaço e acento, e o roteiro confere ainda a abertura por dois cliques, a atualização e a desinstalação.

## Comparações numéricas

| Grandeza | Referência | Resultado |
|---|---|---|
| Energias, frequências, cargas e outras 786 grandezas | cclib | 778 iguais; 6 diferenças em ROCIS e 2 em BOMD, por interpretação distinta |
| Conectividade de 99 moléculas | wwPDB CCD | 5532 ligações certas, 3 a mais, 96 a menos |
| Orbitais, densidade e derivadas | PySCF | 10⁻¹² a 10⁻¹⁵ |
| H, S, G | 13 saídas de ORCA e Gaussian | até 0,002 kcal/mol |
| Frequências e intensidades de IR calculadas | Q-Chem 5.4, água B3LYP/STO-3G | até 4,2 cm⁻¹ e 0,03 km/mol |
| Cargas de Bader, formaldeído | Número de elétrons; grade de 0,06 Å | 16,0000 pela função de onda; 15,97 pela grade |
| Trajetórias DCD, XTC, TRR e NetCDF | MDAnalysis | posições, células e tempos iguais |
| TD-DFT do divinilbenzeno, B3LYP/STO-3G | Gaussian 16 | até 3 cm⁻¹ |
| Atividades Raman do divinilbenzeno, B3LYP/STO-3G | Gaussian 16 | até 1,4 %; frequências até 1,5 cm⁻¹ |
| Acoplamentos hiperfinos, 20 núcleos | Gaussian 16 | até 0,01 MHz |
| Hiperpolarizabilidade do triptofano, HF/STO-3G | Gaussian | até 0,01 ua |
| Difratogramas de pó de quartzo, rutilo e NaCl | pymatgen | posições até 0,002°, intensidades até 0,3 em 100 |
| Fatores de espalhamento de C, Cl e Fe | Tabelas Internacionais de Cristalografia | até 1 % |
| Amplitudes de vibração da água | Difração de elétrons, literatura | 0,069 e 0,112 Å; 0,067 e 0,11 Å |
| Blindagens de RMN do divinilbenzeno | ORCA 4.2 | até 0,054 ppm |
| Força rotatória do primeiro estado do (R)-metiloxirano | Literatura: −17 | −25, B3LYP/6-31+G(d); mesmo sinal |
| Barreiras HCN → HNC, kcal/mol | IRC contra NEB, xTB | 73,22 e 73,23; 53,20 nos dois |
| Barreiras HCN → HNC, kcal/mol | IRC contra NEB, PySCF B3LYP/6-31G(d) | 50,13 e 33,54 nos dois |
| Grupo pontual das moléculas do conjunto G2 | PySCF | todos iguais |
| Primeiro pico de g(r) do argônio líquido | Rahman, 1964 (3,7 Å) | 3,73 Å |

## Desempenho

| Abertura | Tamanho | Tempo | Memória |
|---|---|---|---|
| Janela vazia | | 1,2 s | 171 MB |
| Frequências do ORCA, 20 átomos | 28 kB compactado | 0,02 s | 30 MB |
| Trajetória de 3 mil átomos, 100 quadros | 8,4 MB | 0,24 s | 46 MB |
| Trajetória de 300 átomos, 5 mil quadros | 40 MB | 0,9 s | 75 MB |
| Trajetória de 30 mil átomos, 100 quadros | 86 MB | 2,8 s | 127 MB |

| Cena, 1280 × 800 | Achar ligações | Montar | Cada quadro, sem GPU | Memória |
|---|---|---|---|---|
| 300 átomos | 0,11 s | 1 ms | 19 ms | 215 MB |
| 3 mil átomos | 0,10 s | 1 ms | 31 ms | 218 MB |
| 30 mil átomos | 0,09 s | 13 ms | 75 ms | 334 MB |
| 100 mil átomos | 0,34 s | 45 ms | 175 ms | 406 MB |

| Sólido de 81 312 átomos (GaAs), dump do LAMMPS com 20 quadros | |
|---|---|
| Leitura | 1,7 s |
| Do comando à estrutura na tela, com as ligações | 3,4 a 3,8 s |
| Cada quadro ao girar, sem GPU | 0,5 s |
| Troca de quadro, sem GPU | 0,9 s |

| Campo, formaldeído, 32 funções de base | Pontos | Cálculo | Superfície |
|---|---|---|---|
| Orbital | 762 mil | 0,7 s | 0,2 s |
| Densidade | 762 mil | 0,8 s | 0,2 s |
| ELF | 762 mil | 2,2 s | 0,2 s |
| Potencial eletrostático | 54 mil | 0,7 s | 0,04 s |

O tempo de cálculo dos campos cresce com o número de funções de base.

## Defeitos encontrados pelos testes e corrigidos

- Memória que crescia a cada imagem exportada: de 1399 MB para 215 MB em 150 quadros.
- CREST e xTB que travavam com vários núcleos por paralelismo aninhado.
- Cálculo de energia do xTB que não abria sem a geometria final.
- Exportação para MP4 sem codificador.
- Fragmentos ligados com átomos sobrepostos.
- Energias perdidas em SDF e XYZ periódico.
- Biblioteca que faltava no pacote instalado e impedia desenhar superfícies.
- Estados excitados com Hartree–Fock e com camada aberta que terminavam em erro.
- Estado de transição, IRC e NEB com o xTB 6.6.1 do Ubuntu, que escreve as intensidades em outro formato.

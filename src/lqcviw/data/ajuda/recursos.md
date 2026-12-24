# Recursos e validação

Cada recurso tem uma de cinco classificações.

- **Validado**: implementado e conferido com arquivos ou cálculos reais, com comparação numérica quando há número a comparar.
- **Experimental**: implementado e em uso, conferido em poucos casos ou só visualmente.
- **Parcial**: funciona, mas não cobre tudo o que o nome sugere. A coluna ao lado diz o que falta.
- **Externo**: depende de um programa que não acompanha o LQCViw. Sem ele, o comando fica desabilitado e diz por quê.
- **Não implementado**: não existe e não aparece na interface.

## Visualização 3D

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Bolas e bastões, bastões, arame, CPK, esferas e combinações por átomo | Validado | Testes de cena e imagem |
| 29 esquemas visuais, com galeria da estrutura atual e esquemas próprios | Validado | Cada esquema é desenhado e conferido por teste; os inspirados em outros programas são aproximações visuais, não cópias |
| Fórmula 2D em 8 variantes, com grupos condensados | Validado | Rótulos conferidos em 10 moléculas; usa a projeção atual, sem planificar a estrutura |
| Ligações múltiplas, aromáticas, parciais, iônicas e de coordenação | Validado | Testes de cena; orientação no plano da molécula |
| Ligações de hidrogênio e contatos intermoleculares | Validado | Critérios geométricos em Métodos |
| Poliedros de coordenação | Validado | NaCl, silicatos e fases de titânio |
| Macromoléculas: fita, traço, resíduos | Experimental | Poucas proteínas |
| Estrutura secundária, φ, ψ, ω e Ramachandran | Validado | Resíduo a resíduo igual ao DSSP do MDTraj em 5 proteínas completas |
| Superfícies sólidas, transparentes e em malha | Validado | Volume de esfera analítica com erro de 0,3 % |
| Rótulos, medidas, cargas, dipolo e vetores de vibração | Validado | Comparação com os valores do arquivo |
| Medidas com arco, plano do diedro, centro de anel, etiqueta móvel e aparência ajustável | Validado | Testes da interface; valores iguais aos da geometria |
| Comprimento de todas as ligações, posição da câmera copiada entre documentos | Validado | Testes da interface |
| Perspectiva, ortográfica, luz, material, suavização | Validado | Inspeção de imagens |
| Tema claro e escuro, painéis destacáveis, alta densidade | Experimental | Testado em tela virtual |

## Ligações

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Ligações do arquivo, por raios, valência e carga | Validado | 99 moléculas do dicionário CCD: 5532 ligações certas, 3 a mais, 96 a menos; ordem certa em 1537 de 1573 |
| Ordens de Mayer e Wiberg | Validado | ORCA, xTB e PySCF |
| Coordenação, organometálicos, iônicas | Experimental | Ferroceno, carbonilas, sais; confira em casos incomuns |
| Correção manual sem alterar a geometria | Validado | Testes do editor |

## Leitura de arquivos

A lista por programa está em Formatos de arquivo.

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Vários arquivos e pastas lidos como um cálculo só: otimização com frequências, IRC, varredura, confôrmeros, ADTS | Validado | Cálculos reais de PySCF, xTB, CREST e ADTS divididos em arquivos; os dados são iguais aos de cada arquivo aberto sozinho, e outra molécula ou carga fica à parte |
| NEB dividido em vários arquivos | Experimental | Caminho real gravado no formato do ORCA e em pastas numeradas; falta a pasta completa de um NEB real do ORCA e do VASP |
| ORCA e Gaussian | Validado | 786 grandezas comparadas com o cclib; 8 diferenças analisadas: 6 em ROCIS e 2 em BOMD |
| Diagnóstico do cálculo com trecho de origem | Validado | Saídas normais, interrompidas e com erro |
| Tabelas extraídas de qualquer saída | Experimental | Textos de 12 programas |
| Arquivos truncados, vazios e corrompidos | Validado | Testes automáticos com cortes |
| Função de onda em WFN, WFX, chkfile do PySCF, JSON do ORCA e .aux do MOPAC | Validado | Densidade ou cargas de Mulliken recalculadas iguais às do programa de origem |
| Exportação de WFX e Molden | Validado | Reaberta com a mesma densidade |
| Bandas, DOS e fônons de VASP, Quantum ESPRESSO, SIESTA, ABINIT, Elk, DFTB+, CP2K e phonopy | Validado | Cálculos pequenos feitos com cada programa; VASP comparado com pymatgen e ASE |
| Grades OpenDX | Validado | APBS |
| Pasta de resultados e tabelas de números | Validado | Testes na janela |
| Conversão de .gbw e .chk | Experimental | Testada só com um conversor simulado |
| Demais formatos | Ver Formatos | |

## Editor

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Tabela periódica, átomos, ligações, hidrogênios | Validado | Testes automáticos |
| Fragmentos, grupos, anéis, SMILES | Validado | Todos os fragmentos montados e verificados |
| Complexos de coordenação | Validado | Ângulos ideais das geometrias |
| Distância, ângulo e diedro exatos; mover fragmento | Validado | Erro abaixo de 10⁻⁶ Å |
| Espelhar, alinhar, duplicar, combinar, RMSD com permutação | Validado | Testes automáticos |
| Impor simetria | Validado | Benzeno distorcido volta a D₆h |
| Desfazer, refazer, congelar, restrições | Validado | Testes automáticos |
| Matriz Z editável, em tabela e em texto | Validado | Valores e referências alterados um a um; os átomos anteriores não se movem |

## Cálculos

| Recurso | Situação | Base da avaliação |
|---|---|---|
| MMFF94 e UFF | Validado | RDKit |
| PySCF: energia, otimização, TS, varredura, frequências, solvente | Validado | Executado; frequências e intensidades de IR iguais às do Q-Chem dentro de 5 cm⁻¹ e 0,03 km/mol (água, B3LYP/STO-3G) |
| xTB: energia, otimização, frequências, varredura, solvente | Externo | Executado com xTB 6.8.0 |
| CREST | Externo | Executado com CREST 3.0.2 |
| ORCA | Externo | Entradas geradas e saídas lidas; **execução não testada** |
| Gaussian | Externo | Entradas geradas e saídas lidas; **execução não testada** |
| Convergência ao vivo, cancelamento, limite de memória e núcleos | Validado | xTB, CREST e PySCF |
| Pacote Slurm | Experimental | Script gerado e conferido; não submetido a um cluster |
| IRC (Gonzalez–Schlegel) | Validado | HCN → HNC com PySCF e xTB; barreiras iguais às diferenças entre os pontos estacionários |
| NEB com imagem ascendente | Validado | HCN → HNC: barreiras de 73,2 e 53,2 kcal/mol (xTB), iguais às do IRC; 50,1 e 33,5 (PySCF) |
| TD-DFT e TDHF, camada fechada e aberta (UV-Vis e ECD) | Validado | Divinilbenzeno: até 3 cm⁻¹ do Gaussian 16; sinal da força rotatória do (R)-metiloxirano |
| RMN GIAO, camada fechada, fase gasosa, até GGA híbrido | Validado | Divinilbenzeno: até 0,054 ppm do ORCA 4.2 |
| Atividades Raman, despolarização e polarizabilidade (PySCF) | Validado | Polarizabilidade igual à de campo finito; divinilbenzeno B3LYP/STO-3G: atividades até 1,4 % e despolarizações até 0,002 das do Gaussian 16 |
| Hiperpolarizabilidade estática (PySCF) | Validado | Triptofano, HF/STO-3G: componentes iguais aos do Gaussian 16 dentro de 0,01 ua |
| Orbitais naturais de transição | Validado | Ortonormais; pesos somam 1 |
| Buraco e elétron, transferência de carga | Validado | Força do oscilador recalculada igual à do GAMESS (CIS) e à do PySCF (TD-DFT) |
| Função de onda vizinha à saída | Validado | Só entra com átomos, geometria e energias iguais |
| Decomposição de energia: SAPT (Psi4) e Morokuma–Ziegler (ADF) | Validado | A soma dos termos repete o total impresso |
| Dispersão D3(BJ) e D4 no PySCF, com gradiente e hessiana | Validado | Biblioteca dos autores do método; dímero da água |
| Energia de interação com correção de contrapeso (BSSE) | Validado | Dímero da água, B3LYP-D3(BJ)/def2-SVP: −5,5 kcal/mol (CCSD(T): −5,0) |
| Canais da interação (ETS-NOCV) | Validado | Os pares somam a energia orbital a menos de 1%; H₃B–NH₃: um par N → B com mais de 80%; etano: a ligação σ, um par de cada spin |
| MP2, CCSD, CCSD(T) com extrapolação de base | Validado | H₂ igual à interação de configurações completa; água extrapolada entre −76,36 e −76,39 Eh (limite: −76,376) |
| CASSCF e NEVPT2 | Validado | H₂ com todos os orbitais igual ao CCSD; a escolha do espaço ativo é de quem usa |
| Estabilidade do SCF | Validado | H₂ distendido: encontra a solução dirradicalar |
| Acoplamento magnético J (quebra de simetria) | Experimental | H₂ distendido: até 25 % do valor exato, erro próprio do método |
| Otimização de estado excitado | Validado | Gradiente igual ao do PySCF; S₁ do formaldeído com ligação C–O alongada |
| Cruzamento entre estados de spin (MECP) | Validado | Metileno: diferença abaixo de 0,02 kcal/mol e condição de mínimo conferida |
| Distorção e interação ao longo do caminho | Validado | Diels–Alder: a soma repete a energia total |
| Cálculos em lote, com fila e tabela | Validado | Executado com xTB |
| NICS no centro dos anéis e a 1 Å | Validado | Benzeno: −9,5 e −29,2 (zz, 1 Å), como na literatura |
| N, N + 1 e N − 1 elétrons (ionização, afinidade, Fukui) | Validado | Formaldeído: I = 10,79 eV; experimental 10,88 |
| IRC, NEB, QST, TD-DFT e RMN por ORCA e Gaussian | Externo | Entradas geradas; **execução não testada** |

## Confôrmeros

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Geração ETKDG e otimização | Validado | RDKit |
| Conjuntos do CREST, energias, janelas, Boltzmann | Validado | Populações iguais às do CREST |
| Agrupamento, duplicatas, RMSD com simetria | Validado | Testes automáticos |
| Refino em lote com ORCA, Gaussian, xTB ou PySCF | Validado | Executado com xTB |

## Vibrações e espectros

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Lista, animação imediata, setas presas aos átomos, análise do modo | Validado | Testes da interface com arquivos reais |
| Esconder as setas do movimento, em vibrações e selas | Validado | Teste da interface com arquivos de 13 programas: menu, barra, painéis, animação em curso, imagem exportada e janela reaberta |
| Identificação de selas e de imaginárias residuais | Validado | xTB, PySCF, ORCA, Gaussian e GAMESS; o limite entre sinal e ruído é ajustável |
| Modos a partir da hessiana | Validado | Comparação com ORCA |
| IR, Raman, UV-Vis, ECD | Validado | Área das bandas comparada com a intensidade |
| Absorção de raios X (XAS) | Validado | Borda K do oxigênio no CO, do JSON do ORCA: buraco no oxigênio; área da banda comparada com f |
| VCD | Experimental | Leitura conferida só com arquivo montado no formato do Gaussian; área das bandas igual à força rotatória |
| IR e Raman a partir do FCHK | Validado | Iguais aos da saída do Gaussian 16 |
| RPE: acoplamentos hiperfinos da função de onda | Validado | 20 núcleos do cátion do divinilbenzeno: até 0,01 MHz do Gaussian 16 |
| RPE: espectro em solução e em pó, ajuste ao medido | Validado | Solução exata para V, Mn e H; integral analítica do pó axial; g efetivos 4 e 6 de spins 3/2 e 5/2 |
| RMN: blindagens, deslocamentos, acoplamentos | Validado | Valores do arquivo; a referência é informada por quem usa |
| Comparação com espectro experimental, ajuste de escala e enantiômero por ECD | Experimental | CSV e JCAMP-DX; ajuste conferido com curvas sintéticas |
| RMN contra o experimento: regressão, erros e DP4 | Experimental | Parâmetros do programa dos autores; crotonaldeído E e Z calculados, com referência sintética |
| Bandas com estrutura vibracional | Validado | Distribuição de Poisson e centro da banda iguais aos analíticos; com Duschinsky, igual à diagonalização numérica de dois modos acoplados, a 1 K e a 500 K |
| Tabela de caracteres e rótulos de modos e orbitais | Validado | Γ_vib de livro-texto em 12 moléculas; orbitais com as mesmas representações do PySCF |

## Estrutura eletrônica

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Orbitais, densidade, gradiente, laplaciano, τ | Validado | Diferença de 10⁻¹² a 10⁻¹⁵ em relação ao PySCF |
| Potencial eletrostático | Validado | Integrais do PySCF |
| Densidade de spin, ELF, LOL, RDG, NCI | Validado | Comparação com expressão de referência |
| Interação entre fragmentos δg: IGM (só a geometria) e IGMH (função de onda) | Validado | Derivadas das densidades atômicas contra diferenças finitas; nula sem contato; dímero da água |
| QTAIM: pontos críticos e caminhos de ligação | Validado | Regra de Poincaré–Hopf satisfeita |
| Cargas de Hirshfeld | Validado | Divinilbenzeno: até 0,006 e do ORCA 5; átomos livres até Z = 86 |
| Cargas CHELPG, Merz–Kollman e RESP | Validado | Água em HF/6-31G(d): −0,80 e +0,40; o dipolo das cargas repete o da função de onda |
| Extremos do potencial na superfície (σ-hole) | Validado | CF₃Br: máximo no prolongamento da ligação C–Br |
| Diferença de densidade | Validado | Integral nula entre complexo e fragmentos |
| Funções de Fukui por átomo e em superfície, índices globais | Validado | Somas iguais a 1; identidades entre os índices |
| Orbitais localizados de Pipek–Mezey | Validado | Densidade inalterada; ligações e pares de CH₂O e H₂O⁺ |
| Orbitais de ligação intrínsecos (IBO) e cargas IAO | Validado | Cargas iguais às do PySCF (10⁻¹³ e) em água, formaldeído, diborano, OH e HI; ligações B–H–B de três centros no diborano |
| QTAIM: bacias e cargas de Bader | Validado | Soma igual ao número de elétrons; função de onda e CUBE concordam |
| Momentos de inércia, constantes rotacionais, área e volume de vdW, padrão isotópico | Validado | Expressões analíticas |
| Grupo pontual | Validado | Igual ao do PySCF nas moléculas do conjunto G2 |
| Mulliken, Löwdin, Mayer, Wiberg | Validado | Comparação com ORCA e PySCF |
| DOS, projeções, OPDOS, bandas | Validado | Integral igual ao número de elétrons |
| Cortes 2D, CUBE | Validado | Ida e volta sem perda |

## Reações e termoquímica

| Recurso | Situação | Base da avaliação |
|---|---|---|
| IRC, NEB, varreduras, mapas em duas coordenadas | Validado | Saídas reais do ORCA, Gaussian e xTB |
| IRC do Q-Chem e do Psi4 | Validado (uma saída real de cada) | Energia de cada ponto igual à impressa; nenhum salto entre geometrias vizinhas |
| Mapa 3D de IRC, NEB, varreduras e otimizações | Validado | Não muda com a orientação da molécula; varreduras de 360° do ORCA, Gaussian e xTB fecham sobre si mesmas. O NEB foi testado com cálculos do xTB, não com geometrias gravadas pelo ORCA |
| Superfície 3D de varreduras em duas coordenadas | Validado | Mesma malha do mapa plano; clique leva à geometria certa |
| Diagramas e comparação de mecanismos | Validado | HCN/HNC calculado com PySCF |
| Buscas de sela do ADTS com PySCF: rotas, selas, mínimos, barreiras e IRC | Validado (0.1.0) | Uma busca real completa e a página de caminhos de outra: energias e barreiras iguais nos cinco tipos de arquivo que o ADTS grava, e iguais às do relatório dele |
| Molécula, gráfico 2D e mapa 3D no mesmo ponto da rota | Validado | Testes na janela real; posições do piso conferidas com as distâncias entre os átomos |
| Vibrações, cargas e orbitais de cada sela e mínimo do ADTS | Validado (0.1.0) | Frequências e modo imaginário recalculados a partir da Hessiana gravada |
| Redes do ADTS antigo (`network.json` do motor próprio) | Experimental | Rede sintética produzida pelo código daquele ADTS |
| H, S, G recalculados | Validado | 13 arquivos; diferença máxima de 0,002 kcal/mol |
| Energia de reação com verificação de compatibilidade | Validado | Testes automáticos |
| Eyring e Wigner | Validado | Valores analíticos |
| Túnel de Eckart | Validado | Igual à solução numérica da equação de Schrödinger |
| Arrhenius e efeito isotópico cinético | Validado | Limite clássico de Bigeleisen em alta temperatura |
| Microcinética | Validado | Etapas de primeira ordem e em sequência contra a solução exata; composição de equilíbrio |
| Níveis de um estiramento e de um rotor impedido | Validado | Potencial de Morse; rotor livre e limite harmônico; butano |
| Calculadora de potencial, pKa e Marcus | Validado | Valores resolvidos à mão |
| Frequência de um ciclo catalítico (TOF) | Validado | Casos resolvidos à mão |

## Coordenação e aromaticidade

| Recurso | Situação | Base da avaliação |
|---|---|---|
| τ₄, τ₄′, τ₅, Σ e medida contínua de forma | Validado | Valores publicados entre formas ideais: 33,33 e 16,74 |
| Volume enterrado e mapa estérico | Validado | Interseção de esferas com fórmula exata; PPh₃ em Au(I) |
| Parâmetros Sterimol (L, B₁, B₅), por geometria | Validado | Iguais aos do morfeus em sete substituintes |
| Ângulo de cone de Tolman | Validado | PH₃ 86° (Tolman 87°), PMe₃ 114° (118°); em ligantes flexíveis depende da conformação |
| HOMA | Validado | Benzeno 1,00 |

## Dinâmica e cristais

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Reprodução, alinhamento, RMSD, RMSF, MSD, evolução de medidas | Validado | Trajetórias geradas com xTB e ASE |
| Coeficiente de difusão (Einstein) e espectro vibracional da trajetória | Validado | Passeio aleatório com D conhecido; oscilador de frequência conhecida |
| Distribuição radial | Validado | Argônio líquido: primeiro pico na posição esperada |
| Trajetórias binárias DCD, XTC, TRR, NetCDF | Validado | Posições, células e tempos iguais aos do MDAnalysis |
| Energia livre por metadinâmica (HILLS do PLUMED) | Validado | Igual ao `plumed sum_hills` até 10⁻⁶ kJ/mol, em uma e duas variáveis |
| Energia livre por histograma com viés e por WHAM | Validado | Recupera um potencial conhecido com desvio de 0,1 a 0,2 kJ/mol |
| Trajetórias e estruturas do LAMMPS, inclusive sem elementos | Validado | Posições e células iguais às do MDAnalysis; 81 mil átomos |
| Amber, CHARMM, NAMD, GROMOS, DL_POLY, Desmond e H5MD | Validado | Posições iguais às do MDAnalysis em arquivos reais |
| Densidade, potencial, fônons e GW do ABINIT (NetCDF) | Validado | Densidade integra 8 elétrons no Si e 18 no Ni; DOS de fônons integra 6 no AlAs |
| Trajetórias TNG | Experimental | Abertas, sem leitor independente para comparar |
| Espectro rotacional puro, com isótopos e distorção centrífuga | Validado | Linhas de CO, H₂CO e H₂O dos catálogos CDMS e JPL |
| COHP, COOP e COBI (LOBSTER) | Validado | Leitura igual à do pymatgen em três sólidos; ICOHP do GaAs igual ao publicado pelo AbiPy |
| Massa efetiva a partir das bandas | Validado | Silício: 0,96 mₑ para o elétron longitudinal e 0,27 e 0,67 mₑ para as lacunas pesadas |
| Equação de estado (Birch–Murnaghan, Murnaghan, Vinet) e pressão de transição | Validado | Ajustes iguais aos do ASE; transição igual à da tangente comum |
| Constantes elásticas: médias, estabilidade, direções, Debye | Validado | Silício: valores por direção da literatura |
| Grupo espacial, posições de Wyckoff, célula convencional e primitiva | Validado | spglib; quartzo, rutilo e NaCl |
| Espectro com spin–órbita e composição dos estados (ORCA) | Validado | ROCIS real, três versões do ORCA; TD-DFT no formato publicado no tutorial |
| Constante de cruzamento entre sistemas | Experimental | Fórmula conferida no limite sem barreira; ΔE vertical |
| Elipsoides térmicos do arquivo ou dos modos normais, teste da ligação rígida | Validado | Rutilo e crambina: Ueq igual ao do arquivo; amplitudes iguais às do cálculo independente por ligação; limite clássico |
| Superfície de Hirshfeld do cristal, d_norm, contatos e impressão digital | Validado | Contatos da N-(2-metoxifenil)acetamida até 0,4 ponto dos publicados; curvaturas de esfera, cilindro e sela |
| Zona de Brillouin e caminho de pontos k | Validado | Volume igual ao da célula recíproca em 7 redes; mesmo caminho em células equivalentes |
| Superfície de Fermi (BXSF) | Validado | Modelo de ligação forte com erro da ordem de 10⁻³ da largura da banda; alumínio com PySCF |
| Média planar, função trabalho | Validado | Grafeno: 4,51 eV, igual ao valor obtido direto do cálculo |
| Imagens de STM | Experimental | Densidade exponencial com relevo conhecido; grafeno com PySCF |
| Difratograma de pó | Validado | Posições e intensidades do quartzo, do rutilo e do NaCl até 0,3 (em 100) das do pymatgen |
| Espalhamento de raios X e difração de elétrons por moléculas | Experimental | Picos da curva radial nas distâncias da geometria; amplitudes de vibração da água |
| Constantes elásticas do OUTCAR | Experimental | Conferida só com um bloco montado |
| Célula, réplicas, contorno periódico, planos (hkl) | Validado | Arquivos da COD |

## Projetos e exportação

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Projetos, grupos, notas, busca, integridade dos originais | Validado | Testes automáticos |
| Recuperação de sessão | Validado | Processo morto à força e reaberto: arquivo e edição de volta |
| Cenas no projeto: medidas, câmera, aparência e ligações | Validado | Projeto reaberto em outra pasta com a cena idêntica |
| Material suplementar | Validado | Documento conferido com os cálculos de origem |
| PNG transparente, SVG, PDF, CSV, MP4, GIF | Validado | Arquivos reabertos e conferidos |
| Outros idiomas | Não implementado | Estrutura pronta; só há português |

## Instalação

| Recurso | Situação | Base da avaliação |
|---|---|---|
| Ubuntu 24.04, 26.04 e 26.10 (`.deb` com o próprio Python) | Validado | Instalado, aberto em X11 e Wayland e removido em cada sistema limpo; todos os exemplos lidos |
| Windows (`.exe`, com xTB, D3, D4 e PySCF) | Experimental | Instalado, usado, atualizado e removido em um Windows Server 2025 sem placa de vídeo; falta Windows 10 e 11 com placa real |

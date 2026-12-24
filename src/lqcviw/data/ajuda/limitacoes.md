# Limitações conhecidas

## O que não foi testado

- **Execução do ORCA e do Gaussian pelo LQCViw.** Os dois exigem licença própria e não estavam disponíveis no desenvolvimento. A leitura foi testada com saídas reais e as entradas seguem a documentação de cada programa. Confira a primeira execução no seu computador.
- **Placa de vídeo real.** O desempenho foi medido com desenho por software, em uma máquina sem GPU. Os tempos com placa devem ser menores, mas não foram medidos.
- **ADTS em outras moléculas e versões.** O leitor foi conferido com arquivos reais de duas buscas da versão 0.1.0.dev0 com PySCF, em moléculas de quatro átomos. Buscas interrompidas foram testadas apagando partes desses arquivos, não com uma interrupção real. Uma versão nova do ADTS pode mudar o formato.
- **Mapa 3D com o NEB do ORCA.** A leitura do NEB foi conferida com uma saída real, e a do `_MEP_trj.xyz` com arquivos escritos no mesmo formato. Falta conferir com os dois arquivos do mesmo cálculo.
- **Conjunto com NEB do ORCA e do VASP.** A junção foi testada com cálculos reais de PySCF, xTB, CREST e ADTS e, no caso do NEB do ORCA, com arquivos escritos no formato dele a partir de um caminho real. Falta conferir com a pasta completa de um NEB real do ORCA e com as pastas 00, 01, 02 de um NEB do VASP. Confira no painel Arquivos do conjunto o que foi feito com cada arquivo.
- **Windows com placa de vídeo real.** O instalador é testado em um Windows Server 2025 sem placa de vídeo, com desenho por software. Falta conferir em computadores com Windows 10 e 11.
- **CREST no Windows.** O CREST não tem versão para Windows. Use os confôrmeros do RDKit.
- **Submissão em cluster.** O script Slurm é gerado, não enviado. Partição, conta e módulos dependem do cluster.

## Ligações

- A percepção de ligações é uma estimativa quando o arquivo não as informa. Em metais, clusters e estados de transição, confira e corrija se for preciso.
- Ligações parciais em estado de transição são sugestões geométricas ou vêm de ordens calculadas. Não provam mecanismo.

## Função de onda

- Orbitais e densidades vêm de bases gaussianas. Os do MOPAC, de Slater, são expandidos em gaussianas. Outras bases de Slater (ADF, BAND) e ondas planas só abrem por grades: CUBE, XSF, OpenDX ou os arquivos do VASP.
- Um OpenDX não guarda os átomos. Confira se a grade é da mesma geometria e orientação da estrutura aberta. O potencial do APBS é convertido de kT/e a 298,15 K.
- Orbitais do Turbomole em funções adaptadas à simetria, com pseudopotencial ou com funções g não são lidos. Use o `tm2molden` nesses casos.
- Um `.dat` do GAMESS não traz as energias dos orbitais virtuais nem os pseudopotenciais. Para isso, abra a saída (.log).
- O potencial eletrostático exige o PySCF. Em moléculas grandes, é a etapa mais lenta.
- A integral de um campo em grade regular tem erro perto dos núcleos. Não use como população.
- Com pseudopotencial, a densidade é só a de valência. ELF, NCI e QTAIM perto desses átomos devem ser lidos com cuidado.
- Cargas de Bader por função de onda usam quadratura atômica; por CUBE, a precisão depende da grade. Em CUBE ou CHGCAR só de valência, aparece a população e não a carga.
- Do spin-órbita são lidos o espectro, a composição dos estados e os elementos de matriz impressos pelo ORCA. Orbitais de duas componentes não são lidos.

## Vibrações e termoquímica

- A animação mostra o modo normal com amplitude visual. Não é dinâmica.
- Frequências imaginárias abaixo do limite escolhido (50 cm⁻¹ de início) são tratadas como possível ruído. O limite é uma convenção, não um critério físico.
- Uma frequência imaginária não define a conectividade. É preciso IRC.
- A termoquímica recalculada usa gás ideal, rotor rígido e oscilador harmônico, com correção quase-harmônica opcional. Um rotor interno pode ser tratado à parte, em **Níveis a partir de uma varredura**; a correção não entra sozinha no G do cálculo.
- O número de simetria só é usado na termoquímica quando está no arquivo, é digitado ou é pedido em **Detectar**. A detecção usa a geometria e uma tolerância de 0,05 Å.
- As atividades Raman calculadas pelo PySCF são estáticas (sem dependência do laser) e existem para HF e DFT.

## Cinética

- Wigner vale para túnel pequeno. Eckart supõe um caminho de uma dimensão. Tunelamento com curvatura do caminho, efeitos variacionais e recruzamento não são tratados.
- O efeito isotópico exige a hessiana no arquivo de cada espécie.
- O TOF supõe regime estacionário e um ciclo linear, sem ramificações nem desativação.

## Reatividade, coordenação e aromaticidade

- Índices tirados de HOMO e LUMO dependem muito do funcional. Para valores comparáveis à experiência, use o cálculo com N, N + 1 e N − 1 elétrons.
- Uma afinidade eletrônica negativa indica que o ânion não é estável naquele nível; o valor depende da base.
- As funções de Fukui por orbitais de fronteira falham quando há orbitais quase degenerados. Prefira as três densidades nesse caso.
- Volume enterrado e ângulo de cone descrevem a conformação aberta, não uma média.
- O NICS responde a todas as correntes próximas, não só às do anel. Use NICS(1)zz e compare com outros critérios.
- A correção de contrapeso usa os fragmentos na geometria do complexo: a energia de deformação não está incluída.
- Os canais NOCV exigem HF ou DFT sem solvente. Eletrostática, repulsão de Pauli e dispersão saem somadas, e não separadas como no ADF.
- Os arquivos do LOBSTER são lidos, mas o LOBSTER não é executado pelo LQCViw. As listas ICOHP e a DOSCAR.lobster foram testadas só com arquivos montados a partir do formato descrito.

## Correlação, estados excitados e spin

- CCSD(T) e CASSCF são para moléculas pequenas, e o espaço ativo do CASSCF vai até 14 orbitais. Otimização e gradiente só existem para parte dos métodos; a janela de preparação diz quais.
- O acoplamento J por quebra de simetria trata dois centros. O valor muda muito com o funcional.
- A otimização de estado excitado segue o número do estado. Se dois estados se cruzam no caminho, ela pode passar para o outro.
- O cruzamento entre estados de spin exige PySCF: o xTB não distingue bem estados de spin. O acoplamento spin-órbita não é calculado.
- As bandas vibrônicas são harmônicas e não servem quando a geometria muda muito. Sem as frequências do segundo estado, supõem as mesmas nos dois. Transições proibidas que ganham intensidade por vibração (Herzberg–Teller) não são descritas.
- Nos acoplamentos hiperfinos falta a parte órbita–spin, importante em metais e átomos pesados. O tensor g não é calculado: digite-o ou use o do arquivo. No pó, a hiperfina é tratada em primeira ordem, sem interação de quadrupolo.
- A hiperpolarizabilidade depende muito da base e do funcional: use funções difusas e um funcional de longo alcance.
- O DP4 pressupõe que o isômero certo esteja entre os candidatos.
- A microcinética herda o erro das barreiras: 1,4 kcal/mol muda uma constante em cerca de dez vezes à temperatura ambiente.

## Cálculos

- RMN e NICS pelo PySCF aceitam só camada fechada, fase gasosa e funcionais até GGA híbrido. TD-DFT e NEB com PySCF são lentos a partir de cerca de 10 átomos em bases com funções difusas.
- O NEB do PySCF para com tolerância mais larga e refina a imagem de maior energia como estado de transição.
- O PySCF é adequado para moléculas pequenas e médias. As frequências DFT com intensidade exigem 6N cálculos e podem ser desligadas na janela de preparação.
- Um cálculo local para quando o programa é fechado. Para cálculos longos, use o pacote Slurm ou execute fora do LQCViw.

## Cristais e dinâmica

- O grupo espacial é determinado pelas coordenadas com uma tolerância. Estruturas otimizadas ou medidas podem exigir uma tolerância maior.
- A difração de pó não inclui dispersão anômala, absorção, orientação preferencial nem o dubleto Kα₁/Kα₂, e usa um só fator térmico para todos os átomos.
- A difração de elétrons em fase gasosa não inclui as fases de espalhamento, importantes com átomos pesados.
- Em trajetórias muito grandes, que não cabem na memória, só parte dos quadros é aberta, em intervalos iguais, e um aviso diz quantos.
- Com 80 mil átomos ou mais, girar e reproduzir pode ser lento em um computador sem placa de vídeo.
- O mdcrd do Amber guarda só os lados da célula: uma caixa em octaedro truncado aparece com ângulos retos.
- Trajetórias DCD, XTC, TRR e NetCDF não guardam os elementos: é preciso indicar a estrutura do mesmo sistema (PDB, GRO, TPR, PSF, PRMTOP, XYZ).
- Séries de energia e propriedades da dinâmica dependem de estarem no arquivo.

## Interface

- A fórmula 2D é a projeção da estrutura na orientação atual. Moléculas muito tridimensionais têm traços sobrepostos: gire até ficar legível.
- Scripts do usuário não existem no LQCViw.
- Só há tradução em português. Menus, botões e rótulos passam por um catálogo preparado para outros idiomas; parte das mensagens ainda precisa ser incluída nele.
- A licença do LQCViw ainda não foi definida pelo laboratório. Enquanto isso, não redistribua fora do grupo.

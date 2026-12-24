# Manual

O LQCViw abre, mostra, edita e analisa estruturas e resultados de química computacional. Tudo roda no seu computador. Nenhum dado é enviado para fora.

## 1. Primeiros passos

1. **Abra um arquivo** com Ctrl+O, pelo menu Arquivos ou arrastando para a janela. Pode ser a saída do cálculo, uma estrutura, um CUBE ou uma pasta inteira. O formato é reconhecido pelo conteúdo. A lista está em Ajuda, Formatos de arquivo.
2. O modelo aparece no centro. À esquerda ficam os documentos e tudo o que foi encontrado em cada um. À direita fica o painel do item escolhido. Embaixo fica o gráfico.
3. **Clique em um item da árvore**, como Vibrações ou Orbitais, para abrir o painel dele. Só aparecem os painéis que o arquivo permite.

**Abrir pasta de resultados** (Ctrl+Alt+O) lista tudo o que o LQCViw reconhece em uma pasta e nas subpastas; escolha o que abrir ou monte a tabela de resultados. **Abrir tabela de números** faz o gráfico de qualquer arquivo com colunas, como o RMSD de uma dinâmica.

**Abrir cálculo completo** (Ctrl+Shift+A) junta vários arquivos e pastas de um mesmo cálculo. Veja a seção 5.

A pasta `exemplos` traz cálculos prontos para experimentar cada recurso.

## 2. Mover e selecionar no 3D

| Ação | Como fazer |
|---|---|
| Girar | Arrastar, ou setas do teclado (5°) |
| Girar no plano da tela | Ctrl e arrastar |
| Deslocar | Arrastar com o botão direito ou do meio |
| Aproximar | Roda do mouse, + e − |
| Enquadrar | F, ou duplo clique no fundo |
| Selecionar | Clicar em um átomo; Ctrl e clicar soma à seleção |
| Selecionar uma região | Shift e arrastar |
| Selecionar a molécula inteira | Duplo clique em um átomo |
| Limpar a seleção | Esc |

O botão direito abre o menu do átomo, da ligação ou do fundo. A lista completa de teclas está em Ajuda, Atalhos de teclado.

No painel Seleção também é possível escrever o que selecionar: `C` escolhe os carbonos, `1-12, 20` escolhe pela numeração. A numeração dos átomos começa em 1.

## 3. Medir

Selecione 2, 3 ou 4 átomos: distância, ângulo ou diedro aparecem no painel Seleção. Para fixar a medida no modelo use D, A ou T e clique nos átomos; um centro de anel também pode ser medido. **Evolução** traça a medida ao longo de todas as geometrias do arquivo.

Arraste a etiqueta para mudar o lugar dela. Clique com o botão direito para copiar o valor, trocar a cor, ver a evolução ou, no editor, alterar a medida. **Aparência das medidas** (menu Ferramentas) ajusta casas decimais, unidades, tamanho, traço e etiqueta.

## 4. Aparência

O botão **Esquema visual** da barra troca toda a aparência de uma vez. São 29 esquemas: básicos, cores CPK, publicação, fórmula 2D e à moda de outros programas. **Galeria** mostra a sua estrutura em cada um; clique para aplicar.

- Mude o que quiser no painel **Exibição** e use **Gravar** para criar um esquema seu. **Usar como padrão** vale para os próximos arquivos.
- **Fórmula 2D** (Ctrl+6) desenha letras e traços sobre a orientação atual. Escolha quais H e C aparecem e se grupos como NO₂ ficam condensados. Sai em SVG e PDF por Exportar imagem.
- **Modelo só da seleção** (menu Visualizador) mistura modelos: por exemplo, o centro metálico em bolas e o resto em arame.
- Shift+V mostra as esferas de van der Waals sobre o modelo. Shift+L escreve o comprimento de cada ligação.
- **Copiar** e **Colar posição da câmera** repetem o mesmo ângulo e zoom em outro documento.

Ctrl+1 a Ctrl+6 trocam só o modelo. No painel **Exibição** ficam cores, raios, espessuras, transparência, luz, material, rótulos, contatos, poliedros e macromoléculas. Para mudar só alguns átomos, selecione-os e use **Aparência dos átomos** no painel Seleção.

As ligações do arquivo e as deduzidas pelo programa são diferenciadas: ao selecionar dois átomos, o painel mostra a ordem e a **origem** da ligação. Corrigir uma ligação não altera a geometria nem o arquivo.

## 5. Vários cálculos ao mesmo tempo

Cada arquivo abre em uma aba. Ctrl+T divide a vista e Ctrl+Shift+T passa o documento para o outro lado. **Sincronizar câmeras** gira os dois juntos. **Comparar estruturas** (Ctrl+M) sobrepõe duas geometrias e dá o RMSD, com correspondência automática dos átomos.

### Um cálculo dividido em vários arquivos

Use **Arquivos, Abrir cálculo completo** (Ctrl+Shift+A) quando um cálculo está em mais de um arquivo ou pasta: um NEB com a tabela em um arquivo e as geometrias em outro, a otimização e as frequências em pastas separadas, os dois sentidos de um IRC, uma varredura com uma pasta por ponto ou uma busca do ADTS.

1. Adicione arquivos e pastas, quantos quiser, ou arraste tudo para a janela. Soltar vários arquivos na janela principal também oferece essa opção.
2. A lista mostra o que será feito com cada arquivo, antes de abrir:
   - **Usado**: trouxe dados para o conjunto. A coluna ao lado diz quais.
   - **Repetido**: tem os mesmos dados de outro arquivo da lista.
   - **À parte**: é de outra molécula, de outra carga ou não pôde ser associado com segurança. Não entra na mistura, e pode ser aberto separado pelo botão.
   - **Não lido**: arquivo auxiliar ou em formato que o LQCViw não reconhece.
3. **Abrir como um cálculo só** abre tudo em uma aba, com o caminho, as vibrações, os orbitais e os outros dados que os arquivos tiverem.

O painel **Arquivos do conjunto** diz de onde veio cada dado, mostra o texto de cada arquivo e permite acrescentar ou retirar. O conjunto é guardado e volta em Arquivos recentes. **Salvar conjunto** grava um arquivo .lqcconj com a lista, sem copiar os dados: os originais precisam continuar onde estão, ou mudar de lugar junto com ele.

Dois arquivos só são juntados quando a molécula, a carga, a geometria, a energia e o nível de teoria presentes neles concordam. O que nenhum arquivo traz continua aparecendo como "—".

## 6. Entender um arquivo

- **Resumo**: programa, nível de teoria, energia, estado e principais resultados.
- **Diagnóstico**: se o cálculo terminou, convergência do SCF e da geometria a cada passo, tempos, recursos, avisos do programa e problemas encontrados, com o trecho do arquivo que sustenta cada um.
- **Tabelas do arquivo**: tabelas numéricas presentes no texto, mesmo as que o programa não interpreta. Podem ser ordenadas, exportadas e traçadas.
- **Texto do arquivo**: o conteúdo original com busca, ligado aos resultados.

Ausente aparece como "—". Se um cálculo foi interrompido, abre até onde foi escrito.

## 7. Geometrias, varreduras e trajetórias

O painel **Geometrias** mostra energia por passo. Clique em um ponto do gráfico ou em uma linha da tabela para ver a estrutura. Espaço reproduz, PgUp e PgDown avançam um quadro.

### Gráfico 2D e mapa 3D

Os gráficos ficam embaixo do modelo. Em um IRC, um NEB, uma varredura, uma otimização ou uma busca do ADTS, de qualquer programa, os botões do topo alternam entre **Gráfico 2D**, **Mapa 3D** e **2D e 3D**. O quadradinho no canto direito amplia o gráfico para a janela inteira; clique de novo, ou aperte Esc, para voltar. O atalho é Shift+F11. O botão ao lado solta o gráfico em uma janela própria.

| No mapa 3D | Como |
|---|---|
| Girar | Arrastar, ou setas do teclado |
| Deslocar | Arrastar com o botão direito, com o do meio ou com Shift |
| Aproximar | Roda do mouse, pinça, ou os botões + e − |
| Voltar à vista inicial | Duplo clique, ou menu **Vista** |
| Girar sem parar | **Girar sozinho** |

A altura é a energia. No piso, pontos próximos têm geometrias parecidas. Um clique em qualquer ponto do gráfico ou do mapa leva a molécula até ele, e os controles de animação percorrem o caminho nos três lugares ao mesmo tempo.

Para comparar caminhos da mesma reação, clique em **Fixar curva** e abra o outro arquivo: os dois aparecem no mapa, desde que tenham os mesmos átomos na mesma ordem.

O mapa precisa da geometria e da energia de pelo menos três pontos. No ORCA, as geometrias do NEB e do IRC ficam em `nome_MEP_trj.xyz` e `nome_IRC_Full_trj.xyz`: deixe-as na pasta do `.out`, ou abra-as diretamente.

**Mapa de energia** monta a superfície de uma varredura em duas coordenadas. No **Mapa 3D**, ela aparece em relevo e também pode ser girada. As coordenadas varridas são identificadas sozinhas e podem ser trocadas. Uma trajetória DCD, XTC, TRR ou NetCDF não diz os elementos: se a estrutura não estiver na mesma pasta, o programa pede o arquivo e lembra a escolha. No LAMMPS, quando só há o número do tipo, ele pergunta o elemento de cada um; **Recarregar** permite corrigir a resposta.

**Análise da trajetória** calcula RMSD, RMSF, g(r), deslocamento quadrático médio com o coeficiente de difusão, o espectro vibracional a partir das velocidades e a evolução de medidas. Difusão e espectro precisam do intervalo de tempo entre os quadros.

## 8. Vibrações e espectros

Clique em uma frequência, na tabela ou no espectro: o modelo passa a vibrar na hora. Ajuste amplitude e velocidade. As setas ficam presas aos átomos e se movem com eles. Em **Setas**, no painel, escolha **Desligadas**, **Sentido fixo** ou **Seguem o vaivém**, em que cada uma aponta para onde o átomo está indo. O painel indica quais ligações, ângulos e diedros mais mudam em cada modo.

Para desligar as setas em qualquer arquivo, de qualquer programa, use o botão **Setas** na barra do topo. O mesmo ajuste está na aba **Exibição**, no menu **Visualizador**, no botão direito sobre o modelo e em Shift+S. A escolha vale para todos os documentos, inclusive em imagens e animações exportadas, e fica guardada para a próxima vez.

Ao abrir um arquivo com frequências, o programa diz a natureza do ponto: mínimo, estado de transição (‡ na árvore) ou sela de ordem maior. Frequências imaginárias aparecem como 1148,3i.

- Em uma sela, o modo imaginário já vem selecionado, com as ligações que se formam e se rompem.
- Imaginárias pequenas, abaixo do limite ajustável, são apontadas como possível ruído numérico e não contam para a ordem da sela.
- Se o cálculo procurava uma sela e não a encontrou, ou não tem frequências, isso é avisado.
- **Abrir geometrias deslocadas** cria as duas estruturas de cada lado da sela, para otimizar.

Um único modo imaginário indica sela de primeira ordem. Isso **não** diz quais mínimos ela liga: confirme com um IRC.

IR, Raman, UV-Vis, ECD, absorção de raios X e RMN têm largura e forma de linha ajustáveis. UV-Vis e ECD podem ser vistos em nm, eV ou cm⁻¹. **Comparar espectros** (menu Análise) sobrepõe cálculos entre si e com um espectro experimental em CSV, TXT ou JCAMP-DX. **Ajustar** encontra o fator de escala das frequências, ou o deslocamento em eV, que deixa o cálculo mais parecido com a medida. No ECD, o programa também compara com o enantiômero e diz qual dos dois combina melhor.

**RMN: comparação com o experimento** (menu Análise) recebe a lista de deslocamentos medidos, um por linha (`C1 ; 128,5`; `H5, H6, H7 ; 1,21` para equivalentes). Traz a reta entre calculado e experimental, os erros e, com dois ou mais candidatos abertos, a probabilidade DP4 de cada um.

**RPE: acoplamentos hiperfinos e espectro** (menu Análise) calcula os acoplamentos de cada núcleo a partir de qualquer função de onda de camada aberta, ou usa os que o arquivo traz, e simula o espectro em solução ou em pó, com g anisotrópico, D e E. Os núcleos entram em linhas como `3 1H ; −64,5`. Com um espectro medido aberto, **Ajustar ao medido** refina g, largura e acoplamentos.

**VCD**: quando a saída do Gaussian ou do ORCA traz as forças rotatórias vibracionais, o painel Vibrações oferece o espectro, e **Comparar espectros** testa a configuração absoluta contra a medida.

**Tamanho de um substituinte (Sterimol)** (menu Análise): selecione o átomo de base e o primeiro átomo do substituinte e veja L, B₁ e B₅ em cada geometria. Com confôrmeros, mostra a faixa de cada medida.

**Ligações do sólido (COHP)** aparece ao abrir um arquivo do LOBSTER. A tabela ordena os pares pela força da ligação; marque um ou mais para ver as curvas e os átomos no modelo. Também há a média por par de elementos e, quando o arquivo traz, a separação por orbital.

**Massa efetiva**: o painel Bandas calcula a do elétron e a da lacuna em cada direção do caminho, quando há gap.

**Equação de estado** (Análise, Sólidos) ajusta a energia em função do volume e dá volume de equilíbrio, módulo de compressão e aresta. Reúne sozinha os cálculos abertos do mesmo cristal, a partir de cinco volumes, ou aceita uma tabela colada. Com duas fases, calcula a pressão de transição.

**Constantes elásticas de sólidos** (menu Análise) recebe a matriz 6 × 6 colada, ou a do OUTCAR do VASP, e dá estabilidade, módulos de Voigt, Reuss e Hill, anisotropia, velocidades do som, temperatura de Debye e o módulo em cada direção.

**Bandas com estrutura vibracional** usa a geometria e as frequências de um estado e a geometria do outro para desenhar a progressão vibrônica e dar os fatores de Huang–Rhys e a energia de reorganização. Se os dois arquivos trazem frequências, cada estado entra com as suas.

**Interação entre fragmentos (δg)**, no painel Superfícies, mostra onde duas moléculas ou duas partes escolhidas se tocam: azul para atração forte, verde para dispersão, vermelho para repulsão. Funciona em qualquer molécula, mesmo sem função de onda. Tanto o δg quanto o NCI mostram embaixo o diagrama contra sinal(λ₂)ρ: picos à esquerda são atração, perto de zero dispersão, à direita repulsão.

**Difração de raios X e de elétrons** (menu Análise) simula o difratograma de pó de um cristal, com índices (hkl) e comparação com o medido, e o espalhamento de moléculas em fase gasosa. **Grupo espacial**, no painel Cristal, determina a simetria pelas coordenadas, lista os sítios independentes e cria a célula convencional ou a primitiva.

**Espectro rotacional (micro-ondas)** (menu Análise) usa a geometria e o dipolo para dar as linhas em GHz, com J, Ka e Kc de cada nível. Escreva `C1=13` no campo de isótopos para ver a espécie marcada.

**Zona de Brillouin, pontos k e superfície de Fermi** (menu Análise) desenha a zona do cristal com o caminho recomendado para bandas e escreve a entrada para VASP, Quantum ESPRESSO, SIESTA ou ABINIT. O caminho pode ser editado. Um arquivo BXSF mostra a superfície de Fermi, com a energia e as bandas à escolha.

**Superfícies de sólidos: potencial médio e STM** (menu Análise) usa grades LOCPOT, CHGCAR, PARCHG, XSF ou CUBE. Dá a média em cada plano, a função trabalho e as imagens de STM com corrente ou altura constante.

**Energia livre**, em Análise, Dinâmica e energia livre, soma as gaussianas de uma metadinâmica do PLUMED, faz o histograma de um COLVAR com correção de viés ou junta janelas de guarda-chuva por WHAM. Marca os mínimos, dá a profundidade de cada um e mostra a convergência. Um HILLS aberto pelo menu Arquivos leva direto a esta janela.

**Proteína** mostra o diagrama de Ramachandran, a tabela de φ, ψ e ω e a estrutura secundária de cada resíduo. Clique em um ponto ou em uma linha para achar o resíduo no 3D. Em trajetórias, o gráfico acompanha a parte em hélice e em folha ao longo do tempo.

**Elipsoides térmicos** desenha cada átomo com a amplitude do movimento dele, no estilo ORTEP. Aparece em CIF e PDB que trazem esses valores e em cálculos de frequências, na temperatura escolhida. A tabela dá os valores principais, e o teste da ligação rígida aponta ligações suspeitas numa medida.

**Superfície de Hirshfeld**, nos documentos de cristal, envolve uma molécula e mostra como as vizinhas a tocam. Vermelho marca os contatos curtos, como ligações de hidrogênio. A tabela dá a parte da área de cada contato, e o gráfico é a impressão digital do empacotamento. Clique em um contato para vê-lo isolado. **Aglomerado** abre a molécula com todas as vizinhas, pronta para um cálculo.

**Simetria e tabela de caracteres** mostra a tabela do grupo da molécula, quantos modos há em cada representação e quais são ativos no IR e no Raman. Modos e orbitais recebem o rótulo sozinhos quando o arquivo não o traz.

## 9. Orbitais e superfícies

O arquivo precisa conter a função de onda: Molden, FCHK, WFN, WFX, MWFN, JSON do ORCA, .aux do MOPAC (palavra-chave `AUX`) ou um cálculo PySCF. Um .gbw do ORCA ou .chk do Gaussian é convertido na hora quando o programa está instalado. Sem ele, gere o Molden com `orca_2mkl nome -molden` ou o FCHK com `formchk`. **Exportar função de onda**, no menu Arquivos, grava Molden ou WFX para outros programas.

1. Em **Orbitais**, escolha um nível no diagrama ou na tabela e clique em Mostrar.
2. Em **Superfícies**, escolha densidade, densidade de spin, potencial eletrostático, ELF, LOL, gradiente reduzido, NCI e outros. O isovalor muda a superfície já calculada.
3. **Colorir por** pinta uma superfície com outro campo, por exemplo o potencial sobre a densidade.
4. **Corte 2D** desenha o campo no plano de três átomos selecionados. **Pontos críticos** faz a análise topológica QTAIM.
5. Em **Cargas e ordens de ligação**, calcule Mulliken, Löwdin, Hirshfeld, Bader e as cargas ajustadas ao potencial (CHELPG, Merz–Kollman e RESP) a partir da função de onda.
6. Em **Orbitais**, o conjunto **Localizados** troca os orbitais ocupados por ligações, pares isolados e caroços, com nome.
7. **Importar grade** traz um campo de outro programa (CUBE, OpenDX, XSF, VASP) para a geometria aberta, e **Exportar** grava um CUBE.
8. Com o potencial eletrostático na superfície, os **extremos** marcam os pontos de maior e menor valor, como o σ-hole de um halogênio.
9. **Diferença de densidade** subtrai a densidade de fragmentos ou de outro cálculo com a mesma geometria.

**Densidade de estados** traça DOS, projeções por elemento, átomo ou momento angular, e OPDOS entre fragmentos.

**Reatividade** dá dureza, potencial químico, eletrofilicidade e as funções de Fukui: f⁺ mostra onde um nucleófilo ataca, f⁻ onde um eletrófilo ataca. Os valores aparecem por átomo, em cores no modelo e em superfície.

**Estados excitados** mostra a composição de cada estado e, quando o arquivo traz os orbitais e os coeficientes da excitação, os orbitais naturais de transição e o grupo **Buraco e elétron**: densidade de onde o elétron sai, densidade para onde vai, a diferença entre as duas, a parcela de cada átomo e a distância entre os centróides. Selecione um fragmento no 3D e use **Transferência a partir da seleção** para saber quanto da excitação leva carga dele para o restante.

Nas saídas do ORCA com `DoSOC`, escolha **com spin–órbita** para ver o espectro corrigido e a mistura de spin de cada estado. **Cruzamento entre sistemas** lista os acoplamentos entre singletos e tripletos e estima a velocidade de cada passagem com a reorganização e a temperatura que você informar.

**Função de onda ao lado da saída.** Ao abrir `nome.out` ou `nome.log`, o LQCViw procura `nome.molden`, `nome.molden.input`, `nome.fchk`, `nome.wfx` e semelhantes na mesma pasta. Se os átomos, a geometria e as energias dos orbitais forem os mesmos, os orbitais e as superfícies ficam disponíveis no próprio documento, e o Resumo diz de que arquivo vieram.

## 10. Construir e editar

Ctrl+N cria uma estrutura e Ctrl+E edita a que está aberta. A edição é feita em uma cópia.

- **Átomo**: clique no vazio para adicionar; clique em um átomo para ligar; arraste de um átomo a outro para criar a ligação. Alt e arrastar move os átomos.
- **Fragmentos**: grupos funcionais, anéis e ligantes da lista, ou um SMILES com **Gerar 3D**.
- **Complexo de coordenação**: metal, geometria e ligante.
- **Coordenadas**: distância, ângulo e diedro exatos no painel Seleção, com ou sem o fragmento ligado.
- **Matriz Z**: aba Coordenadas, opção Matriz Z. Duplo clique muda um valor; os átomos que dependem dele acompanham. Trocar o átomo de referência não muda a geometria.
- **Transformar**: duplicar, espelhar, centralizar, alinhar e combinar.
- **Restrições**: congele átomos ou fixe medidas; elas seguem para a otimização.

Desfazer e refazer guardam até 200 passos. Depois de montar, use Ctrl+L para otimizar com campo de força. Isso só limpa a geometria: não substitui um cálculo eletrônico.

## 11. Preparar e executar cálculos

Ctrl+J abre a preparação. Escolha programa, tarefa, método, base, solvente, carga, multiplicidade, núcleos e memória. A entrada aparece como texto e pode ser revisada antes.

Tarefas de reação e de propriedades, também no menu Ferramentas:

- **IRC**: parte da sela aberta e desce para os dois lados.
- **NEB**: pede o produto, que deve estar aberto com os átomos na mesma ordem.
- **TD-DFT**: estados excitados, com UV-Vis e ECD.
- **RMN**: blindagens GIAO. Marque **Calcular também o TMS** para ter a referência no mesmo nível, ou informe-a no painel RMN.
- **Reatividade**: três cálculos, com N, N + 1 e N − 1 elétrons, para ionização, afinidade e funções de Fukui.
- **Aromaticidade (NICS)**: blindagem no centro de cada anel e a 1 Å.
- **Pós-HF**: escolha MP2, CCSD, CCSD(T) ou CASSCF como método no PySCF. MP2 e CC aceitam extrapolação de base; no CASSCF, indique o espaço ativo por orbitais atômicos (ex.: `C 2pz`) ou por números, com NEVPT2 opcional.
- **Seguir até a solução SCF estável**: testa se a energia desce ao quebrar a simetria. Use em dirradicais e metais.
- **Acoplamento magnético J**: escolha os átomos de um dos centros. Dá J pelo método de quebra de simetria e a curva de suscetibilidade.
- **Otimização de estado excitado**: relaxa S₁, T₁ ou outro estado e dá absorção, emissão e energias de reorganização.
- **Cruzamento entre estados de spin (MECP)**: acha a geometria de menor energia em que dois estados de spin têm a mesma energia.
- **Distorção e interação**: abra um IRC, NEB ou varredura e escolha os fragmentos. Mostra quanto da barreira vem de deformar cada parte e quanto a interação devolve.
- **Energia de interação**: escolha os átomos do fragmento 1. Se a estrutura tem duas moléculas, a primeira já vem preenchida. O resultado traz a correção de BSSE. Em HF e DFT sem solvente, o painel **Canais da interação (NOCV)** separa doação, retrodoação e polarização: marque um par e veja a densidade que ele desloca.

Em frequências com o PySCF, **Atividades Raman** calcula o espectro Raman, a razão de despolarização ρ e a polarizabilidade. O tempo cresce de duas a três vezes.

No PySCF, **Dispersão** soma D3(BJ) ou D4 à energia, ao gradiente e à hessiana.

IRC e NEB rodam com PySCF ou xTB. As demais rodam com PySCF. Para ORCA e Gaussian, a entrada é gerada.

- **Executar neste computador** só fica disponível se o programa estiver instalado. O andamento aparece em Cálculos, com energia e geometria ao vivo, e pode ser cancelado.
- **Calcular** escolhe entre a estrutura exibida, todas as geometrias do documento e todas as estruturas abertas. Um lote entra em fila e roda um cálculo por vez. Ao final, **Abrir o lote** traz os resultados e **Tabela** grava energias e estados em CSV.
- **Salvar entrada** grava o arquivo para usar em outro lugar.
- **Salvar pacote para Slurm** grava entrada e script de submissão. Preencha partição, conta e módulos conforme o cluster. O LQCViw não acessa o cluster.

Em Ajuda, **Diagnóstico e programas externos** mostra o que foi encontrado e permite indicar o caminho do ORCA, Gaussian, xTB e CREST.

## 12. Confôrmeros

**Gerar confôrmeros (RDKit)** cria um conjunto e otimiza com MMFF94 ou UFF. **Buscar com CREST** faz a busca com xTB. Ao abrir um conjunto, o painel Confôrmeros dá energias relativas, populações de Boltzmann, grupos por RMSD e duplicatas, e exporta a seleção para refinar em lote.

## 13. Reações

- **Energia de reação**: monte reagentes e produtos com coeficientes. O programa recusa a conta quando a reação não está balanceada e avisa quando os níveis de teoria diferem.
- **Diagramas de reação e mecanismos** (Ctrl+R): vários caminhos no mesmo gráfico, com barreiras e exportação.
- **Cinética** (Ctrl+Shift+K): escolha reagentes, sela e produtos entre os cálculos abertos. Traz a constante de velocidade, túnel de Wigner ou Eckart, gráfico de Arrhenius e efeito isotópico. Também aceita uma barreira digitada.
- **Ciclo catalítico**: no diagrama de mecanismos, marque a opção para obter o TOF e as etapas que o determinam.
- **Microcinética**: escreva as etapas com suas barreiras (`A + B -> C ; 15 ; -3`) ou traga-as dos cálculos e da rede do ADTS. O gráfico mostra as concentrações no tempo.
- **Níveis a partir de uma varredura**: constantes vibracionais de um estiramento, com anarmonicidade, ou níveis e termoquímica de um rotor impedido.
- **Calculadora**: conversão de energias, potencial de redução, pKa e taxa de Marcus.
- **Busca de selas do ADTS**: veja abaixo.

### Caminhos e selas do ADTS

Abra o arquivo **`NOME.adts`**. Ele traz tudo o que a busca gravou: selas, mínimos, rotas, IRC, vibrações e orbitais. Também abrem a pasta da busca, o `.zip` dela, `NOME.out`, `NOME_caminhos.html`, `NOME_rotaN.log` e `NOME_rotaN_trj.xyz`, cada um com o que contém. Se o `.adts` estiver na mesma pasta do `.out`, o LQCViw junta os dois.

O painel **Caminhos e selas** tem:

- as rotas, cada uma com uma cor, a barreira, por onde passa e a situação dada pelo ADTS. Marque quais aparecem nos gráficos e clique em uma para percorrê-la;
- os passos com a barreira direta e a inversa, em energia eletrônica, E + ZPE, H ou G, quando o arquivo traz essas grandezas;
- os mínimos e as selas, com a frequência imaginária. Clique em um para ver a geometria. Em uma sela, as setas mostram o modo imaginário; para escondê-las, desmarque **Setas do movimento nas selas**;
- **Vibrações, cargas e orbitais**, que abre os dados completos do ponto, e **Abrir IRC da sela**.

O gráfico e o mapa mostram todas as rotas marcadas. Para alternar entre 2D e 3D, ampliar e mover o mapa, veja "Gráfico 2D e mapa 3D", na seção 7.

## 14. Propriedades da molécula e cristais

**Propriedades da molécula** (Ctrl+Shift+M) dá massa, momentos de inércia, constantes rotacionais, dimensões, área, volume e grupo pontual. **Impor simetria** cria uma cópia com a simetria exata. **Padrão isotópico** traça o espectro de massas teórico da fórmula.

**Esfera de coordenação** aparece quando há um metal ou elemento pesado: índices τ, forma mais próxima, distâncias, ângulos, volume enterrado, mapa estérico e ângulo de cone. Escolha o centro e o átomo doador. Para outro centro, selecione o átomo antes de abrir o painel.

**Anéis e aromaticidade** lista os anéis com HOMA e, se calculado, NICS.

O painel **Cristal** mostra a célula e seus parâmetros, coordenadas fracionárias, réplicas, planos (hkl) e poliedros.

## 15. Figuras e dados

- **Exportar imagem** (Ctrl+P): PNG em alta resolução, com fundo transparente opcional.
- **Exportar animação**: MP4, GIF ou sequência PNG de trajetória, vibração ou giro.
- **Gráficos**: botão de exportação do próprio gráfico, em SVG, PDF, PNG ou CSV, com título, eixos e tamanho ajustáveis.
- **Gráfico de dados**: traça qualquer arquivo de colunas.
- **Tabela de resultados** (Ctrl+Shift+R): compara todos os cálculos abertos e exporta em CSV.
- **Material suplementar** (menu Análise): reúne coordenadas, energias, frequências imaginárias e nível de teoria dos cálculos abertos em um documento pronto para o artigo.

## 16. Projetos e recuperação

Um projeto (.lqcproj) guarda a lista de arquivos, grupos, etiquetas e notas, e também como cada documento aberto estava: geometria, câmera, aparência, medidas e ligações corrigidas. Os originais ficam onde estão e nunca são modificados. Se um deles mudar ou sumir, o projeto avisa.

A sessão é salva a cada 20 segundos. Depois de uma queda, o programa oferece reabrir o que estava em uso, inclusive edições não salvas.

## 17. Linha de comando

```
lqcviw saida.out                         abre na interface
lqcviw info *.out                        resume os cálculos no terminal
lqcviw info --juntos neb/ ts/ freq.out   lê tudo como um cálculo só
lqcviw converter saida.out final.xyz     última geometria; --todas exporta todas
lqcviw imagem saida.out figura.png       gera a figura sem abrir a janela
lqcviw diagnostico                       programas encontrados
```

No Windows, o comando é `lqcviw-cli.exe`, na pasta em que o LQCViw foi instalado (em geral `%LOCALAPPDATA%\Programs\LQCViw`).

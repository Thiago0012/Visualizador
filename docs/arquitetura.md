# Arquitetura

Aplicativo de desktop em Python 3.12, com Qt 6 (PySide6) e um motor 3D próprio em OpenGL 3.3. São cerca de 19 mil linhas, em camadas com dependência em um só sentido.

| Camada | Pasta | Responsabilidade | Depende de |
|---|---|---|---|
| Núcleo | `core/` | Modelo de dados, elementos, unidades, geometria, percepção de ligações | nada |
| Leitura e escrita | `io/` | Um módulo por família de formatos; `registry.py` reconhece pelo conteúdo | core, science |
| Ciência | `science/` | Função de onda, campos, QTAIM, espectros, termoquímica, confôrmeros, reações, dinâmica, cristais, DOS | core, io |
| Cena 3D | `render/` | Câmera, montagem da cena, desenho por instâncias | core |
| Editor | `editor/` | Operações sobre a estrutura, com desfazer e refazer | core |
| Motores | `engines/` | Entradas, execução em processo separado, Slurm | core, io |
| Projetos | `project/` | Projeto, sessão e recuperação | core, editor, io |
| Interface | `ui/` | Janela, painéis, diálogos, gráficos | todas |

Só `ui/` importa Qt. As outras camadas funcionam pela linha de comando e nos testes, sem janela.

## Decisões

**Por que não Godot.** Godot é um motor de jogos. Daria a cena 3D, mas menus, tabelas, painéis destacáveis, gráficos, impressão em SVG e PDF e acesso às bibliotecas científicas de Python teriam de ser refeitos. Qt já oferece isso e é o que os programas científicos usam.

**Por que um motor 3D próprio, e não VTK ou Avogadro.** A cena molecular precisa de poucas formas (esferas, cilindros, malhas) e de controle fino sobre aparência e seleção. Esferas e cilindros são calculados no fragmento, exatos em qualquer ampliação, e enviados por instância: um átomo custa poucos bytes, não uma malha. Isso eliminou cerca de 560 MB de dependência e a aparência herdada.

**Gráficos próprios.** O mesmo código desenha na tela, em SVG, em PDF e em PNG, então a figura exportada é igual à vista.

**Leitores próprios com cclib como apoio.** ORCA, Gaussian, xTB, VASP, QE e CP2K têm leitores próprios, que guardam a linha de origem de cada valor. O cclib cobre os demais programas.

**Ausente não é zero.** Um dado que o arquivo não traz é `None` em todas as camadas e aparece como "—". Valores calculados pelo LQCViw são marcados como derivados.

**Cálculos em processo separado.** Cada execução tem pasta própria, argumentos separados (sem shell), cancelamento do grupo de processos e limite de tempo. A janela continua livre.

**ADTS por contrato.** `io/adts_search.py` lê os arquivos da busca com PySCF e `io/adts.py`, o `network.json` do motor antigo. Os dois entregam a mesma `Network`, então a interface não sabe de qual arquivo ela veio. Versões de esquema desconhecidas são recusadas com mensagem. Nenhum código do ADTS é importado.

**Vários arquivos, um cálculo.** `io/bundle.py` lê cada arquivo pelo leitor de sempre e depois junta os `Document`. Separa moléculas e cargas, une caminhos e pontos só quando geometria, energia e nível concordam, e registra em `Part` o destino de cada arquivo. O campo `file` das propriedades, modos, orbitais e transições diz de onde o dado veio.

**Um ponto, três vistas.** `science/routes.py` transforma a rede em rotas com coordenada, energia e marcas, e `science/pathmap.py` calcula o piso do mapa. O painel (`ui/panels_network.py`), o gráfico plano (`ui/plot.py`) e o mapa (`ui/pathmap.py`) só mostram esses números e seguem o mesmo índice de quadro. `ui/charts.py` cuida da área de gráficos: alternar, ampliar e soltar.

## Fluxo de um arquivo

1. `io/registry.load` descompacta, reconhece o formato e chama o leitor em uma tarefa de fundo.
2. O leitor devolve um `Document` com um ou mais `Calculation`, cada um com seus `Frame`, modos, orbitais, transições e propriedades.
3. `ui/main.available` decide quais painéis existem para aquele cálculo.
4. Cada painel lê o cálculo e pede ao `DocView` que mostre a geometria, o modo ou a superfície.

## Acrescentar um formato

Escreva uma função que receba o caminho e devolva `Document`, registre em `io/registry.py` com um teste de conteúdo, e inclua um arquivo real em `tests/test_leitores.py`.

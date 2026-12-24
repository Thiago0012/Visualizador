# Corpus independente do wwPDB Chemical Component Dictionary

Arquivos SDF das coordenadas ideais e ligações curadas obtidos do RCSB PDB. O benchmark oculta as ligações do algoritmo e usa a tabela como referência para avaliar os pares. As coordenadas ideais podem ter origem computacional. Os exemplos de centros metálicos não são um conjunto de distâncias experimentais medidas. [Dicionário](https://www.wwpdb.org/data/ccd) · [Política de uso e CC0](https://www.wwpdb.org/about/usage-policies)

| Componente | SDF de origem | SHA-256 dos bytes originais |
|---|---|---|
| ATP | [ATP_ideal.sdf](https://files.rcsb.org/ligands/download/ATP_ideal.sdf) | `49771f22888401cca960f46ba8fede47afa71ead3b9643efe5385d78e94c8d81` |
| B12 | [B12_ideal.sdf](https://files.rcsb.org/ligands/download/B12_ideal.sdf) | `feb87ed1a04cce4e18f695576d6f93b103caa27619b7866d82c21a11456d4d7b` |
| CNC | [CNC_ideal.sdf](https://files.rcsb.org/ligands/download/CNC_ideal.sdf) | `3f0e78435faadcfad2fec1a5df50b6985c33b5eafa29ab17973760676923f7b0` |
| FAD | [FAD_ideal.sdf](https://files.rcsb.org/ligands/download/FAD_ideal.sdf) | `9a6e71dd91b605796a5d8f6fb02f90247b2a8da675421c8dc69b645741a97205` |
| FES | [FES_ideal.sdf](https://files.rcsb.org/ligands/download/FES_ideal.sdf) | `805454885c4d89f38aefad867e872d202de530897232085cfa128d5c43b626c2` |
| GSH | [GSH_ideal.sdf](https://files.rcsb.org/ligands/download/GSH_ideal.sdf) | `d7bc09a872cb304344363d86b10710357c9c841036dfafa1bd9a92a262179a3a` |
| HEC | [HEC_ideal.sdf](https://files.rcsb.org/ligands/download/HEC_ideal.sdf) | `0709ab3bf00d37966ae1f9260e1fdf51fb0a92aa8282068816473eebde0bb117` |
| HEM | [HEM_ideal.sdf](https://files.rcsb.org/ligands/download/HEM_ideal.sdf) | `e30f0722b52b64c0972a6af2ab44664753fce574309a7234835800ad6040f7b5` |
| NAD | [NAD_ideal.sdf](https://files.rcsb.org/ligands/download/NAD_ideal.sdf) | `8cfdceb5be08a5a99032afdda53dff845e791cb6391df4619e99c3dd765f2215` |
| PLP | [PLP_ideal.sdf](https://files.rcsb.org/ligands/download/PLP_ideal.sdf) | `af90feb1c13161f2bca5e75b58bed06ce4071cc5dc5997d8be1743fb4972a0c8` |
| SAM | [SAM_ideal.sdf](https://files.rcsb.org/ligands/download/SAM_ideal.sdf) | `257518db3fd927c60e1ed80febbd21e99e5edebf068a62dabeb79f090962bfc3` |
| SF4 | [SF4_ideal.sdf](https://files.rcsb.org/ligands/download/SF4_ideal.sdf) | `843a964d07fa21ada9c338abf5242cb9ce2ff4f3f0e76f2d152531ef9620ed9a` |

## Estudo metálico exploratório

Os subdiretórios `calibration/` e `external/` registram os downloads para um estudo posterior. Cada arquivo provém de https://files.rcsb.org/ligands/download/ seguido pelo nome publicado e sua integridade consta em SHA256SUMS. O ajuste exploratório rejeita estruturas coincidentes, grafos repetidos e identidades presentes na avaliação. O modelo em distribuição não incorpora o resultado deste ajuste adicional.

## Controle molecular posterior à dev11

Os SDF em `pos_dev11/` vieram do mesmo serviço público RCSB e conservam os bytes originais. A amostra de conveniência predefinida foi ALF, BEF, MO4, WO4, PT1, PLT, RU1, RUC, RHM, IR3, AUF, NIK e CUA. CUA já fazia parte do acervo. IR3, MO4 e NIK não passaram na verificação de geometria 3D do leitor de calibração. PLT e PT1 não atenderam ao filtro de centro e aresta. As sete estruturas incluídas têm pelo menos uma ligação anotada e contêm Be, Al ou um centro do bloco d. A identidade molecular por SMILES canônico foi confrontada com os SDF CCD anteriores e os três arquivos de ajuste RDKit.

Execute `PYTHONPATH=starter python benchmarks/abp_validacao_externa.py`. O benchmark cria registros novos só com coordenadas e espécies, compara com as tabelas CCD retidas e discrimina os erros por par. Os sete componentes somam 122 ligações anotadas. O automático pós-dev11 e o legado recuperaram as 122, com zero ligações adicionais. Componentes ideais isolados fornecem um controle de conectividade. Ficam fora desse ensaio as ordens fracionárias, interações com a vizinhança da proteína e geometrias experimentais distorcidas.

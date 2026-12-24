# Origem dos exemplos

Todos os arquivos podem ser recriados com `python tools/gerar_exemplos.py`, exceto os marcados como externos e as pastas benzeno_nics, diels_alder, diels_alder_distorcao, dimero_agua, formaldeido_cation, formaldeido_fukui, formaldeido_nto, formaldeido_s1, hf_varredura, metileno_mecp, complexos e crotonaldeido_rmn, recriadas pelo `calc.json` de cada uma (complexos: xTB a partir do RDKit). Nenhum contém dados do laboratório.

| Pasta | Conteúdo | Origem |
|---|---|---|
| moleculas | Aspirina, cafeína, dipeptídeo de alanina | RDKit, MMFF94 |
| formaldeido_b3lyp | Otimização e frequências | PySCF, B3LYP/6-31G(d) |
| agua_cation_uhf | Cátion da água, dubleto | PySCF, UHF |
| hcn_hnc | HCN, HNC e o estado de transição entre eles; `irc`: caminho a partir da sela | PySCF, B3LYP/6-31G(d) |
| etilenoglicol_xtb, ferroceno_xtb | Otimização; frequências no primeiro | xTB 6.8.0, GFN2-xTB |
| butano_diedro_xtb | Varredura relaxada do diedro central, 37 pontos | xTB 6.8.0 |
| mapa_2d | Varredura relaxada de dois diedros do etilenoglicol, 144 pontos | xTB 6.8.0 |
| propanodiol_crest | 21 confôrmeros | CREST 3.0.2 |
| dinamica | Dipeptídeo a 300 K; argônio líquido periódico | xTB; ASE com Lennard-Jones |
| metadinamica | Partícula em um potencial periódico de duas dimensões, com o `plumed.dat` usado | PLUMED 2.9 (`plumed pesmd`) |
| proteinas | Ubiquitina 1UBI e crambina 1EJG (**externo**: Protein Data Bank; doi:10.1073/pnas.97.7.3171 para a 1EJG) | PDB, domínio público (CC0) |
| cristais | Quartzo e rutilo (**externo**: Crystallography Open Database, referências em `benchmarks/data/cod/ORIGEM.md`); N-(2-metoxifenil)acetamida (**externo**: tabela suplementar de Acta Cryst. (2019) E75, doi:10.1107/S2056989019006972, acesso aberto); NaCl | COD; CC BY; gerado |
| cristais/aluminio.bxsf | Bandas 2 e 3 do alumínio em malha 20 × 20 × 20 | PySCF, LDA/gth-szv |
| grafeno | Potencial eletrostático e densidade de estados em torno do nível de Fermi, com 14 Å de vácuo | PySCF, LDA/gth-dzvp |
| solidos/silicio_volumes.xyz | Silício em nove volumes | PySCF, LDA/gth-dzvp, malha k 3 × 3 × 3 |
| lobster_gaas | COHP do GaAs, por orbital (**externo**) | Valores do LOBSTER dos dados de teste do pymatgen (MIT), regravados no formato do COHPCAR.lobster |
| amonia_borano | Canais da ligação entre BH₃ e NH₃ (NOCV) | PySCF, BP86-D3(BJ)/def2-SVP |
| benzeno_nics | NICS do benzeno | PySCF, B3LYP/6-31G(d) |
| dimero_agua | Energia de interação com correção de BSSE | PySCF, B3LYP-D3(BJ)/def2-SVP |
| diels_alder | IRC de butadieno + eteno → ciclo-hexeno | xTB 6.8.0, GFN2-xTB |
| formaldeido_cation | Cátion do formaldeído: `vertical`, na geometria do neutro; `relaxado`, otimizado, com frequências | PySCF, B3LYP/6-31G(d) |
| diels_alder_distorcao | Distorção e interação ao longo do IRC de diels_alder | xTB 6.8.0, GFN2-xTB |
| formaldeido_s1 | Geometria do primeiro estado excitado singleto | PySCF, B3LYP/6-31G(d) |
| metileno_mecp | Cruzamento entre o singleto e o tripleto do CH₂ | PySCF, B3LYP/6-31G(d) |
| formaldeido_fukui | N, N + 1 e N − 1 elétrons | PySCF, B3LYP/def2-SVP |
| formaldeido_nto | TD-DFT com orbitais naturais de transição | PySCF, B3LYP/def2-SVP |
| hf_varredura | Varredura da distância do HF, para níveis vibracionais anarmônicos | PySCF, B3LYP/def2-SVP |
| crotonaldeido_rmn | Blindagens de RMN dos isômeros E e Z do crotonaldeído, com TMS no mesmo nível | PySCF, B3LYP/6-31G(d,p)//B3LYP/6-31G(d) |
| complexos | [AuCl(PPh₃)] | xTB 6.8.0, GFN2-xTB |
| programas/quantum_espresso, quantum_espresso_ferro | Silício: SCF, bandas, DOS projetada, fônon em Γ e densidade; ferro com spin | Quantum ESPRESSO 7.6; pseudopotenciais do pacote quantum-espresso-data |
| programas/phonopy | Fônons do CuAu com o potencial EMT do ASE | phonopy |
| programas/siesta, siesta_ferro | Silício (relaxação, bandas e DOS, LDA) e ferro com spin (PBE), base pequena; pseudopotenciais do Pseudo-Dojo distribuídos com o ABINIT | SIESTA 5.4.2 |
| programas/mopac, cp2k, dftb, nwchem, psi4 | Água, OH e formaldeído em cálculos pequenos, para conferir a leitura | MOPAC 22.0.6, CP2K, DFTB+, NWChem 7.2.2 e Psi4 |
| programas/psi4/sapt_agua.out | Dímero da água, SAPT0/jun-cc-pVDZ | Psi4 |
| programas/abinit, elk | Silício com malha pequena, só para conferir a leitura | ABINIT 9.10.4 e Elk 9.2.12 |
| programas/orca, programas/gaussian | Divinilbenzeno em ORCA e Gaussian (**externo**) | Dados de teste do cclib 1.8.1, BSD-3-Clause |
| metila_rpe | Radical metila planar, para acoplamentos hiperfinos | PySCF, B3LYP/IGLO-III |
| rede_adts | Rede sintética, sem significado químico | Código do ADTS |

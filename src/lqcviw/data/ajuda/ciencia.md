# Métodos e referências

Este documento descreve o que cada módulo calcula, com equações, unidades, convenções de sinal, hipóteses, limites, algoritmo, referência e validação. Valores lidos de um arquivo são exibidos como estão nele. Valores calculados pelo LQCViw aparecem com a origem "derivado".

Unidades internas: Å para posições, Eh para energias, cm⁻¹ para frequências, u para massas, unidades atômicas para campos. Conversões: CODATA 2018 (1 Eh = 627,5095 kcal/mol = 2625,500 kJ/mol = 27,211386 eV; 1 bohr = 0,529177211 Å).

## 1. Percepção de ligações

**Ordem de precedência.** Correção do usuário, conectividade do arquivo, índices de Mayer ou Wiberg do cálculo, geometria. Cada ligação guarda a origem, e as inferidas podem ser marcadas com traço (Exibição, "Marcar ligações inferidas").

**Critério geométrico.** Dois átomos são candidatos quando d < r_A + r_B + δ, com raios covalentes de Cordero et al. (Dalton Trans. 2832, 2008). O valor de δ depende da classe do par: 0,40 Å para covalente (e no máximo 1,30 vezes a soma dos raios), 0,45 Å para coordenação, 0,35 Å para iônica. Pares com hidrogênio usam limites menores. O número de vizinhos é limitado por elemento, e o excedente mais longo vira contato.

**Ordens.** Emparelhamento das valências livres por comprimento, com anéis conjugados planos descritos como aromáticos.

**Ligação de hidrogênio.** D–H···A com H···A ≤ 2,5 Å e ângulo D–H···A ≥ 120°.

**Estado de transição.** Com uma única frequência imaginária, pares cuja distância varia de forma dominante nesse modo são desenhados como ligações parciais. É uma representação e não prova a conectividade.

**Limites.** A geometria não distingue uma ligação longa de um contato curto. Em complexos e pontes de hidreto, use índices de ligação do cálculo ou corrija à mão.

**Validação.** 99 componentes do Chemical Component Dictionary (wwPDB): 74 com conectividade idêntica, 5532 ligações corretas, 3 excedentes, 96 ausentes (na maioria ligações metal–ligante longas); 1537 de 1573 ordens iguais. Quartzo α: Si com 4 O. Rutilo: Ti com 6 O.

## 2. Função de onda, orbitais e densidade

ψ_i(r) = Σ_μ C_μi φ_μ(r), com φ gaussianas contraídas até l = 6, esféricas ou cartesianas. ρ(r) = Σ_μν P_μν φ_μ φ_ν. Densidade de spin: ρ_α − ρ_β, positiva onde há excesso de elétrons α.

**Convenções dos arquivos.** Programas diferem na normalização e na fase das funções. O leitor testa as convenções conhecidas e adota a que torna os orbitais ortonormais, mostrando o desvio máximo de ‖CSCᵀ − 1‖. Se nenhuma serve, o arquivo é recusado para desenho.

**Sinal dos orbitais.** A fase global de um orbital é arbitrária. Só o sinal relativo entre lóbulos tem significado.

**Grade.** Regular, com passo automático (até cerca de 0,8 milhão de pontos, entre 0,08 e 0,30 Å) ou fixo de 0,30 Å (rascunho), 0,20 Å (normal), 0,12 Å (alta) ou 0,08 Å (muito alta). A integral da densidade em grade regular superestima ou subestima o número de elétrons por causa da cúspide nuclear, em até alguns por cento. Ela não deve ser usada como população.

**Isosuperfície.** Marching cubes (Lewiner et al., J. Graph. Tools 8, 1, 2003). Área pela soma dos triângulos; volume por contagem de células com fração na fronteira. Numa esfera de raio 1,3 Å com passo 0,1 Å o erro é menor que 1 % nos dois.

**Validação.** Valores, gradientes e Hessianas contra o PySCF em pontos aleatórios: diferença de 10⁻¹² a 10⁻¹⁵ ua. Integral de |ψ|² = 1 dentro de 0,5 % com passo de 0,15 Å. Densidade de spin de H₂O⁺ integra a 1 dentro de 0,5 %.

## 3. Potencial eletrostático

V(r) = Σ_A Z_A/|r − R_A| − ∫ ρ(r′)/|r − r′| dr′, em Eh/e. Positivo onde uma carga de prova positiva é repelida. As integrais são analíticas (libcint, via PySCF); com pseudopotencial, Z_A é a carga efetiva. A cor numa superfície de densidade (padrão 0,001 e/bohr³) vai de vermelho, negativo, a azul, positivo. Requer PySCF.

## 4. Localização eletrônica e interações não covalentes

τ = ½ Σ n_i|∇ψ_i|², D = τ − |∇ρ|²/(8ρ), D₀ = (3/10)(3π²)^(2/3) ρ^(5/3)

- **ELF** = 1/[1 + (D/D₀)²], entre 0 e 1. Vale 0,5 no gás homogêneo. Becke e Edgecombe, J. Chem. Phys. 92, 5397 (1990).
- **LOL** = 1/(1 + τ/D₀). Schmider e Becke, THEOCHEM 527, 51 (2000).
- **NCI**: s = |∇ρ|/[2(3π²)^(1/3) ρ^(4/3)], colorido por sinal(λ₂)ρ. Negativo: atração; próximo de zero: dispersão; positivo: repulsão estérica. Johnson et al., JACS 132, 6498 (2010).

Hipótese: densidade de um único determinante. Com pseudopotencial, o caroço ausente afeta ELF e LOL perto do núcleo. Validação: ELF no caroço 1s maior que 0,95; dímero da água com mínimo de s entre H e O e λ₂ negativo.

## 5. Topologia da densidade (QTAIM)

Pontos com ∇ρ = 0, por Newton com Hessiana analítica. Classificação pelos sinais dos autovalores: BCP (3,−1), RCP (3,+1), CCP (3,+3). Os núcleos são tomados como atratores. Caminho de ligação: subida de ρ a partir do BCP. Elipticidade ε = λ₁/λ₂ − 1. G é a densidade de energia cinética; V = ∇²ρ/4 − 2G; H = G + V.

Conferência de Poincaré–Hopf: n(NCP) − n(BCP) + n(RCP) − n(CCP) = 1. Se não fecha, o programa declara a busca incompleta. Limite: a busca de pontos críticos não localiza atratores não nucleares. Bader, *Atoms in Molecules*, Oxford (1990).

## 6. Cargas, ordens de ligação e dipolo

- **Mulliken**: q_A = Z_A − Σ_{μ∈A} (PS)_μμ. Depende muito da base.
- **Löwdin**: q_A = Z_A − Σ_{μ∈A} (S^½ P S^½)_μμ.
- **Mayer**: B_AB = Σ_{μ∈A,ν∈B} [(PS)_μν(PS)_νμ + (P^sS)_μν(P^sS)_νμ]. Mayer, Chem. Phys. Lett. 97, 270 (1983).
- **Wiberg** na base ortogonalizada de Löwdin.
- **Hirshfeld**: q_A = Z_A − ∫ρ(r) ρ_A⁰(r)/Σ_B ρ_B⁰(r) dr. Átomos livres esféricos em PBE com polarização de spin, base ANO-RCC. Hirshfeld, Theor. Chim. Acta 44, 129 (1977). Outros programas usam átomos livres ligeiramente diferentes, o que muda as cargas em alguns milésimos.
- **Dipolo** em D, vetor do negativo para o positivo. Em íons depende da origem, tomada como a do arquivo.

## 7. Densidade de estados

DOS(E) = Σ_i g(E − ε_i). Projeção de Löwdin: c_i(A) = Σ_{μ∈A} [(S^½C)_μi]²; de Mulliken: Σ_{μ∈A} C_μi (SC)_μi. OPDOS positiva indica caráter ligante. Em moléculas é o alargamento de níveis discretos. A soma das contribuições é 1 em cada orbital, dentro de 10⁻⁴. Hoffmann, Rev. Mod. Phys. 60, 601 (1988).

## 8. Vibrações

A Hessiana é ponderada pelas massas dos isótopos mais abundantes, e translações e rotações são projetadas. ν̃ = √λ/(2πc); λ negativo dá frequência imaginária, escrita com "i". Na animação, x(t) = x₀ + A·sen(ωt)·v/max|v|, com A em Å. A amplitude é visual e não a amplitude quântica.

"O que se move neste modo" mostra a variação de cada coordenada interna para um deslocamento pequeno e a fração da energia cinética de cada átomo, |v_A|²m_A/Σ.

**Natureza do ponto.** As frequências imaginárias acima do limite (50 cm⁻¹ de início, ajustável) contam para a ordem da sela; as menores são listadas como possível ruído de grade ou de convergência. Uma única imaginária pequena em um cálculo de estado de transição é aceita como sela plana, com aviso. O texto do modo de reação vem da variação das distâncias entre átomos próximos ao longo do modo; o sinal do modo é arbitrário.

**Regra fixa.** Uma frequência imaginária indica um ponto de sela. Quais mínimos ele liga só se afirma com IRC ou descida equivalente.

**Intensidades de IR nos cálculos PySCF.** A = 974,8801 |∂μ/∂Q|² km/mol, com ∂μ/∂R por diferenças centrais do dipolo (passo de 0,005 Å, 6N cálculos SCF).

**Atividades Raman nos cálculos PySCF.** S = 45 a′² + 7 γ′², em Å⁴/u, e ρ = 3γ′²/(45 a′² + 4γ′²), com a′ e γ′² as derivadas da média e da anisotropia da polarizabilidade. A polarizabilidade estática vem das equações de resposta acopladas; as derivadas, das mesmas 6N geometrias do IR. ρ = 0,75 marca um modo despolarizado, não totalmente simétrico.

## 9. Espectros

| Espectro | Curva | Largura padrão (FWHM) |
|---|---|---|
| IR | ε(ν̃) = 100 A g(ν̃)/ln 10, A em km/mol | 12 cm⁻¹ |
| Raman | (ν̃₀ − ν̃)⁴/{ν̃[1 − exp(−hcν̃/kT)]}·S, relativo ao máximo | 12 cm⁻¹ |
| UV-Vis | ε(ν̃) = f g(ν̃)/4,319·10⁻⁹ | 0,33 eV |
| Raios X (XAS), acima de 100 eV | σ(E) = 109,76 f g(E), em Mb | 1,0 eV |
| ECD | Δε(ν̃) = R ν̃ g(ν̃)/22,97 | 0,33 eV |
| RMN | δ = σ_ref − σ | 0,02 ppm (¹H), 0,5 ppm |

g é gaussiana, lorentziana ou pseudo-Voigt (50 %), com área 1. As larguras são escolhas de apresentação e não um resultado do cálculo. Raman: Polavarapu, J. Phys. Chem. 94, 8106 (1990). A referência de RMN deve vir do mesmo nível de cálculo; não há valor embutido. A média de Boltzmann entre confôrmeros exige mesma fórmula, nível e programa. Validação: área das curvas igual à soma das intensidades dentro de 10⁻⁴.

## 10. Termoquímica

Gás ideal, rotor rígido e oscilador harmônico. Frequências imaginárias são excluídas e contadas na tela.

- **RRHO**: S_v = R Σ [x/(eˣ − 1) − ln(1 − e⁻ˣ)], x = hcν̃/kT.
- **Quase-RRHO** de Grimme: S = wS_v + (1 − w)S_r, w = 1/[1 + (ω₀/ω)⁴], ω₀ = 100 cm⁻¹. Chem. Eur. J. 18, 9955 (2012).
- **Truhlar**: frequências menores que ω₀ elevadas a ω₀ só na entropia. J. Phys. Chem. B 115, 14556 (2011).

G = H − TS. O estado padrão é 1 atm, ou a concentração informada: ΔG(1 atm → 1 mol/L) = RT ln(24,465) = +1,894 kcal/mol por espécie a 298,15 K. O número de simetria rotacional é informado pelo usuário ou lido do arquivo.

**Validação.** S°(Ar, 1 bar) = 154,84 J/(mol K); CODATA 154,846. S°(H₂O) dentro de 0,3 J/(mol K) do valor NIST. 13 saídas de ORCA e Gaussian reproduzidas dentro de 0,002 kcal/mol.

## 11. Cinética

k = κ(k_BT/h) exp(−ΔG‡/RT), em s⁻¹ para processo unimolecular, ou pseudo-unimolecular no estado padrão usado. Túnel de Wigner: κ = 1 + (hν‡/k_BT)²/24, confiável só quando κ ≲ 2. Não inclui recruzamento nem controle por difusão.

- **Túnel de Eckart**: transmissão exata por uma barreira assimétrica com as alturas (E + ZPE) dos dois lados e a curvatura da sela, integrada na distribuição de Boltzmann. Eckart, Phys. Rev. 35, 1303 (1930); Johnston e Heicklen, J. Phys. Chem. 66, 532 (1962).
- **Arrhenius**: Ea e A do ajuste linear de ln k contra 1/T na faixa escolhida.
- **Efeito isotópico**: razão entre constantes com a mesma hessiana e massas trocadas. Bigeleisen e Mayer, J. Chem. Phys. 15, 261 (1947).
- **TOF**: (k_BT/h)(e^(−ΔG/RT) − 1)/Σ_ij exp[(T_i − I_j − δG_ij)/RT], com δG_ij = ΔG da reação quando o TS vem depois do intermediário e 0 nos outros casos. Kozuch e Shaik, Acc. Chem. Res. 44, 101 (2011).

O programa avisa e identifica quando se subtraem energias de níveis de teoria, programas ou temperaturas diferentes.

## 12. Confôrmeros

Geração com ETKDGv3 (RDKit) e MMFF94 ou UFF, ou busca com CREST. RMSD mínimo por Kabsch entre as permutações topologicamente equivalentes (até 200 automorfismos). Agrupamento pelo líder: percorre em ordem de energia e abre um grupo quando o RMSD ao líder de todos os grupos passa do limiar. Duplicatas: ΔE < 0,05 kcal/mol, constantes rotacionais dentro de 1 % e RMSD < 0,125 Å, no espírito do CREGEN (Pracht et al., PCCP 22, 7169, 2020).

p_i = exp(−E_i/RT)/Σ. Usa as energias do arquivo, sem correção térmica nem degenerescência.

## 13. Caminhos e mecanismos

A barreira de um caminho discreto é a do ponto calculado mais alto, nunca de um valor interpolado. "Maior subida" é o máximo de E(sela j) − E(mínimo i), com i antes de j. Não é o *energetic span* de um ciclo catalítico. O mapa de duas coordenadas reconhece malhas regulares, traça curvas de nível entre pontos vizinhos e marca mínimos e selas da malha, não da superfície real. Células sem cálculo ficam vazias.

**Buscas do ADTS.** O estado (certificado, candidato, inconclusivo, rejeitado) é o declarado pelo ADTS. O LQCViw não promove uma sela a certificada nem liga uma sela a dois mínimos só porque há uma frequência imaginária. Quando o arquivo não informa a conexão, ela aparece como não informada. Os ramos de descida do ADTS antigo são mostrados como tais e não como IRC.

Coordenada de reação: soma das distâncias entre pontos vizinhos em coordenadas ponderadas pela raiz das massas (u½·bohr), depois da sobreposição de Kabsch. As barreiras vêm das energias dos pontos estacionários, nunca da curva. A barreira direta é E(sela) − E(mínimo anterior) e a inversa, E(sela) − E(mínimo seguinte).

**Mapa 3D dos caminhos.** Vale para o ADTS e para IRC, NEB, varreduras e otimizações de qualquer programa. Altura: energia. Piso: as duas primeiras componentes principais das distâncias entre todos os pares de átomos, que não dependem da posição nem da orientação da molécula. Em cristais, onde a célula já fixa a orientação, são usadas as posições dos átomos, sem os saltos de borda nem a translação do conjunto. Acima de 4000 distâncias, ficam as que mais variam. O rodapé informa quanto da variação cabe nas duas direções. Quando a página do ADTS já traz as posições do piso, são usadas as dela. O mapa **não** é uma superfície de energia potencial: só há energia nos pontos calculados, e por isso nada é desenhado entre as rotas.

## 14. Dinâmica

RMSD e RMSF após sobreposição de Kabsch; o RMSF usa a estrutura média iterada. g(r) = n(r)/(4πr²Δr ρ), com imagem mínima e corte na metade da menor altura da célula. Deslocamento quadrático médio com média sobre origens. Trajetórias periódicas são desdobradas supondo que nenhum átomo anda mais de meia célula por quadro.

Difusão: D = lim MSD/(6t), com reta ajustada entre 20 % e 80 % dos intervalos. Espectro vibracional: Σ m|v(ω)|², com velocidades por diferenças entre quadros, janela de Hann e correção da atenuação das diferenças.

Validação: gás ideal em célula triclínica, g(r) = 1 dentro de 8 %; argônio líquido a 94,4 K, primeiro máximo entre 3,5 e 3,95 Å (Rahman, Phys. Rev. 136, A405, 1964: 3,7 Å).

## 15. Cristais

d_hkl = 1/|h a* + k b* + l c*|; 2θ = 2 arcsen(λ/2d). A posição da reflexão é geométrica: não há intensidades nem extinções sistemáticas. "Célula completa" repete átomos de faces, arestas e vértices e completa a esfera de coordenação dos centros, só na tela. Validação: NaCl (a = 5,6402 Å), 2θ(200) = 31,70° com Cu Kα₁, densidade 2,163 g/cm³.

## 16. Bacias e cargas de Bader

Cada bacia reúne os pontos cujo caminho de maior aumento da densidade termina no mesmo núcleo; q = Z − ∫ρ na bacia. Com função de onda, a integração usa células de Becke com grade radial e angular em cada átomo e a subida pelo gradiente analítico. Com CUBE ou CHGCAR, usa os pesos de Yu e Trinkle entre pontos vizinhos da grade. A soma das populações é mostrada e deve repetir o número de elétrons. Atratores sem núcleo, como no Li₂, aparecem à parte. Becke, J. Chem. Phys. 88, 2547 (1988); Yu e Trinkle, J. Chem. Phys. 134, 064111 (2011).

## 17. IRC, NEB, estados excitados e RMN

- **IRC**: Gonzalez e Schlegel, J. Chem. Phys. 90, 2154 (1989), em coordenadas ponderadas pela massa, a partir do modo imaginário. As pontas são otimizadas até os mínimos.
- **NEB**: caminho inicial IDPP (Smidstrup et al., J. Chem. Phys. 140, 214106, 2014), tangente melhorada e imagem ascendente (Henkelman et al., J. Chem. Phys. 113, 9901 e 9978, 2000), com o otimizador do ASE. A imagem mais alta pode ser refinada como estado de transição.
- **TD-DFT**: resposta linear do PySCF. Força do oscilador no calibre do comprimento e força rotatória no da velocidade.
- **RMN**: blindagens com orbitais GIAO, Wolinski, Hinton e Pulay, JACS 112, 8251 (1990). O deslocamento é σ de referência menos σ; a referência deve ser calculada no mesmo nível.

## 18. Propriedades da molécula

Momentos de inércia e constantes rotacionais usam o isótopo mais abundante de cada elemento. Área e volume são os da união das esferas de van der Waals, com pontos em cada esfera (Shrake e Rupley, J. Mol. Biol. 79, 351, 1973); a área acessível soma o raio da sonda. O grupo pontual vem da busca das rotações e reflexões que levam a molécula nela mesma dentro da tolerância. Impor simetria faz a média das posições por todas as operações. O padrão isotópico combina as abundâncias naturais e, em íons, desconta a massa dos elétrons.

## 19. Fórmula 2D

É a projeção da estrutura, com as mesmas ligações do modelo 3D. H omitidos são contados no rótulo do átomo a que estão ligados. Grupo condensado é um átomo com um só vizinho não terminal e dois ou mais heteroátomos terminais.

## 20. Reatividade

I = E(N−1) − E(N) e A = E(N) − E(N+1) na mesma geometria, ou I ≈ −ε(HOMO) e A ≈ −ε(LUMO). μ = −(I + A)/2; η = I − A (Parr e Pearson, JACS 105, 7512, 1983; há autores que usam a metade desse valor); S = 1/η; ω = μ²/2η (Parr, Szentpály e Liu, JACS 121, 1922, 1999); ω⁻ = (3I + A)²/16(I − A) e ω⁺ = (I + 3A)²/16(I − A) (Gázquez, Cedillo e Vela, J. Phys. Chem. A 111, 1966, 2007).

f⁺ = ρ(N+1) − ρ(N), f⁻ = ρ(N) − ρ(N−1), Δf = f⁺ − f⁻. Por átomo, são diferenças de cargas de Hirshfeld. Sem as três densidades, usa f⁺ ≈ |LUMO|² e f⁻ ≈ |HOMO|². Yang e Mortier, JACS 108, 5708 (1986); Morell, Grand e Toro-Labbé, J. Phys. Chem. A 109, 205 (2005).

## 21. Orbitais localizados e de transição

- **IAO e IBO**: os orbitais atômicos intrínsecos são os átomos livres (base mínima MINAO) polarizados para conter exatamente os ocupados. Deles vêm cargas quase independentes da base e os orbitais de ligação intrínsecos, com expoente 4 na localização. G. Knizia, J. Chem. Theory Comput. 9, 4834 (2013). A partir do rubídio exigem pseudopotencial, e lantanídeos e actinídeos não têm referência.
- **Pipek–Mezey**: rotação dos ocupados que maximiza a soma dos quadrados das populações atômicas, aqui de Löwdin; caroço e valência em separado. J. Chem. Phys. 90, 4916 (1989). Em ligações duplas, σ e π ficam separadas.
- **Orbitais naturais de transição**: decomposição em valores singulares da matriz de transição. Martin, J. Chem. Phys. 118, 4775 (2003).
- **Buraco e elétron**: com T a matriz de amplitudes de norma 1, ρ do buraco vem de T·Tᵀ nos ocupados e ρ do elétron, de Tᵀ·T nos virtuais. A parcela de cada átomo e os números de transferência de carga usam a base de Löwdin. Plasser e Lischka, J. Chem. Theory Comput. 8, 2777 (2012).
- Nas saídas de TD-DFT que só imprimem X, a parte de desexcitação Y fica de fora. A análise descreve bem o caráter do estado, mas o dipolo de transição que sairia dela não é o do programa.
- **Resposta do PySCF (frequências, Raman e TD-DFT)**: a parte de resposta usa uma grade de integração mais leve que a do SCF. Nos testes, a diferença ficou abaixo de 1 cm⁻¹ nas frequências e de 10⁻⁵ Eh nas excitações.
- **Orbitais do MOPAC**: os coeficientes estão na base ortogonalizada e passam por S^(−½) antes do desenho; cada função de Slater é ajustada por gaussianas.

## 22. Esfera de coordenação

- τ₄ = (360 − α − β)/(360 − 2θ), θ = 109,47° (Yang et al., Dalton Trans. 955, 2007); τ₄′ (Okuniewski et al., Polyhedron 90, 47, 2015); τ₅ = (β − α)/60 (Addison et al., Dalton Trans. 1349, 1984); Σ = soma de |90 − φ| nos 12 ângulos cis.
- **Medida contínua de forma**: 0 na forma perfeita e 100 no máximo, com o centro incluído. Pinsky e Avnir, Inorg. Chem. 37, 5575 (1998).
- **Volume enterrado**: esfera de 3,5 Å, raios de Bondi × 1,17, sem hidrogênios. Falivene et al., Nat. Chem. 11, 872 (2019).
- **Ângulo de cone**: 2/n Σ dos semiângulos dos substituintes, com M–P de 2,28 Å e raios de Bondi. Tolman, Chem. Rev. 77, 313 (1977).

Os parâmetros Sterimol (Verloop, Hoogenstraaten e Tipker, 1976) medem um substituinte a partir do átomo de base: L ao longo da ligação, com os 0,40 Å da definição original somados, e B₁ e B₅, a menor e a maior largura perpendiculares. Usam os raios de Bondi com 1,10 Å para o hidrogênio (Mantina et al., J. Phys. Chem. A 113, 5806, 2009) ou 1,20 Å, à escolha. Tabelas antigas usam os raios CPK e não são comparáveis.

## 23. Aromaticidade

- **HOMA** = 1 − (1/n) Σ α(R_ótimo − R)². Krygowski, J. Chem. Inf. Comput. Sci. 33, 70 (1993).
- **NICS** = −σ em pontos sem átomo, com GIAO. Schleyer et al., JACS 118, 6317 (1996).

## 24. Energia de interação e dispersão

E_int = E_AB(AB) − E_A(AB) − E_B(AB), com cada fragmento na base do complexo inteiro. Boys e Bernardi, Mol. Phys. 19, 553 (1970). D3(BJ): Grimme, Ehrlich e Goerigk, J. Comput. Chem. 32, 1456 (2011). D4: Caldeweyher et al., J. Chem. Phys. 150, 154122 (2019).

## 25. Correlação eletrônica, estabilidade e magnetismo

- **MP2, CCSD e CCSD(T)** do PySCF, com caroço congelado opcional. O diagnóstico T₁ acima de 0,02 sugere caráter multiconfiguracional (Lee e Taylor, Int. J. Quantum Chem. Symp. 23, 199, 1989). Extrapolação de base em dois pontos: exp(−α√X) para o Hartree–Fock e X^(−β) para a correlação, com α e β de cada família (Neese e Valeev, JCTC 7, 33, 2011).
- **CASSCF** com orbitais ativos por AVAS (Sayfutyarova et al., JCTC 13, 4063, 2017), por número ou em torno do gap. **NEVPT2** fortemente contraído: Angeli et al., J. Chem. Phys. 114, 10252 (2001).
- **Estabilidade**: autovalor negativo da hessiana orbital indica solução mais baixa. O programa segue o autovetor até não haver mais nenhum.
- **Acoplamento J**, com H = −2J S₁·S₂: J = −(E_alto − E_BS)/(⟨S²⟩_alto − ⟨S²⟩_BS). Yamaguchi, Takahara e Fueno, Chem. Lett. 1986, 625. J negativo é antiferromagnético. A quebra de simetria dá uma estimativa e depende muito do funcional.

## 26. Cargas do potencial eletrostático

Mínimos quadrados entre o potencial da função de onda e o das cargas, com a carga total fixa. **CHELPG**: grade cúbica até 2,8 Å (Breneman e Wiberg, J. Comput. Chem. 11, 361, 1990). **Merz–Kollman**: camadas a 1,4; 1,6; 1,8 e 2,0 raios (J. Comput. Chem. 11, 431, 1990). **RESP**: dois estágios com restrição hiperbólica e hidrogênios de CH₂ e CH₃ equivalentes (Bayly et al., J. Phys. Chem. 97, 10269, 1993); o padrão dos campos de força é HF/6-31G(d). Átomos no interior da molécula ficam mal determinados: o programa mostra o erro do ajuste.

**Extremos na superfície**: máximos e mínimos do potencial na isosuperfície de 0,001 e/bohr³. O σ-hole é o máximo no prolongamento da ligação do halogênio (Politzer, Murray e Clark, PCCP 15, 11178, 2013).

## 27. Superfícies de estados

- **Estado excitado**: otimização com o gradiente do TD-DFT. Em moléculas pequenas, a matriz de resposta é diagonalizada por inteiro, o que evita raízes perdidas. Reorganização: diferença entre a energia vertical e a adiabática em cada superfície. As energias são eletrônicas, sem ponto zero.
- **MECP**: mínimo de E₁ sujeito a E₁ = E₂, por programação quadrática sequencial com multiplicador de Lagrange. Conceito em Harvey et al., Theor. Chem. Acc. 99, 95 (1998). O MECP não diz se a troca de spin é rápida: falta o acoplamento spin-órbita.
- **Distorção e interação**: ΔE(ξ) = ΔE_distorção(ξ) + ΔE_interação(ξ), com fragmentos na geometria que têm no caminho. Bickelhaupt e Houk, Angew. Chem. Int. Ed. 56, 10070 (2017). Sem correção de BSSE.
- **Canais da interação (ETS-NOCV)**: a densidade de partida P₀ junta os orbitais ocupados dos dois fragmentos, ortogonalizados entre si. ΔP = P − P₀ é diagonalizada em pares ±ν, e cada par vale ν(F₊₊ − F₋₋), com a matriz de Fock no ponto médio entre P₀ e P. Mitoraj, Michalak e Ziegler, J. Chem. Theory Comput. 5, 962 (2009). A transferência entre fragmentos usa a partição de Löwdin. As energias não levam contrapeso.

## 28. Bandas vibrônicas e níveis de uma varredura

- **Vibrônica**: osciladores deslocados com as mesmas frequências nos dois estados. ΔQ é a diferença das geometrias projetada nos modos; S = ωΔQ²/2ħ e λ = Σ Sħω. Perfil no domínio do tempo (Lax, J. Chem. Phys. 20, 1752, 1952). Com as frequências dos dois estados, Q_i = J Q_f + K (Duschinsky), e o perfil sai da função de correlação térmica exata dos dois osciladores harmônicos, sem lista de estados (forma equivalente em Baiardi, Bloino e Barone, JCTC 9, 4097, 2013). Sem Herzberg–Teller.
- **Estiramento e rotor**: equação de Schrödinger de uma dimensão resolvida sobre a curva da varredura. No rotor, o potencial é uma série de Fourier e o momento de inércia é o reduzido entre as duas partes.

## 29. Microcinética e contas rápidas

Lei de ação das massas com constantes de Eyring no estado padrão de 1 mol/L; a constante inversa vem do equilíbrio. Constantes acima do limite de difusão (10¹⁰ L mol⁻¹ s⁻¹) são limitadas a ele. Volume e temperatura constantes, mistura perfeita. **Energia composta**, no material suplementar: G = E(nível alto) + [G − E](nível baixo), na mesma geometria. **Redução**: E° = −ΔG/nF − E_ref. **pKa**: ΔG/(RT ln 10), com o próton em água a −270,29 kcal/mol (hidratação de Tissandier et al., J. Phys. Chem. A 102, 7787, 1998) ou por troca com um ácido de referência, que costuma errar menos. **Marcus**: k = (2π/ħ)|V|²(4πλk_BT)^(−½) exp[−(ΔG + λ)²/4λk_BT] (Rev. Mod. Phys. 65, 599, 1993).

## 30. RMN contra o experimento

Regressão linear entre δ calculado e experimental, por elemento, para retirar o erro sistemático. **DP4**: a probabilidade de cada candidato é o produto das probabilidades dos seus erros, em uma distribuição normal com σ = 2,269 ppm (¹³C) e 0,187 ppm (¹H), dividida pela soma entre os candidatos. Smith e Goodman, JACS 132, 12946 (2010); os desvios são os do programa PyDP4 dos autores. A probabilidade só compara os candidatos fornecidos: se o correto não está entre eles, o resultado engana. Os desvios foram obtidos com um nível de teoria próprio, e em outro nível servem como aproximação.

## 31. Representações irredutíveis

As operações do grupo vêm da própria geometria. A tabela de caracteres é calculada pela álgebra das classes (Burnside e Dixon) e recebe os símbolos de Mulliken (J. Chem. Phys. 23, 1997, 1955). Um modo ou orbital, com os seus degenerados, recebe a representação de maior projeção. Em C₂ᵥ e D₂ₕ planas, x é perpendicular ao plano; outra escolha troca B₁ com B₂.

## 32. RPE

- **Hiperfina**: contato de Fermi e termo dipolar da densidade de spin, normalizados por 2S. A_iso = (μ₀/4π) g_e μ_B g_N μ_N (8π/3) ρₛ(R_N)/2S. A parte órbita–spin não entra. Os momentos nucleares são os da tabela de Stone, At. Data Nucl. Data Tables 90, 75 (2005).
- **Solução**: núcleos equivalentes somados em spins totais, com a hiperfina em segunda ordem.
- **Pó**: níveis eletrônicos por diagonalização de H = μ_B B·g·S + D[S_z² − S(S+1)/3] + E(S_x² − S_y²), hiperfina em primeira ordem, probabilidades com o campo de micro-ondas perpendicular e média sobre a esfera. O fator de campo variável segue Aasa e Vänngård, J. Magn. Reson. 19, 308 (1975).

## 33. Hiperpolarizabilidade

β é a derivada numérica da polarizabilidade analítica com o campo (±0,002 ua), na convenção μ(F) = μ₀ + αF + ½βF². β_tot é o módulo do vetor β_i = Σ_j β_ijj, β∥ = (3/5) β·μ/|μ|, e β_HRS é a média do espalhamento hiper-Rayleigh. O Gaussian imprime β com o sinal oposto; o LQCViw o inverte para que os programas fiquem comparáveis. São valores estáticos: medidas a laser têm dispersão.

## 34. Constantes elásticas

Médias de Voigt e Reuss e a de Hill entre elas. Estabilidade: todos os autovalores de C positivos (Mouhat e Coudert, Phys. Rev. B 90, 224104, 2014). Anisotropia universal: Ranganathan e Ostoja-Starzewski, Phys. Rev. Lett. 101, 055504 (2008). A temperatura de Debye vem das velocidades do som médias (Anderson, 1963).

## 35. Interação entre fragmentos

δg = |Σ abs(∇ρ_A)| − |Σ ∇ρ_A|, com o valor absoluto por componente e A percorrendo os fragmentos: só é grande onde as densidades de dois fragmentos se encontram com gradientes opostos. **IGM** soma átomos livres e dispensa função de onda (Lefebvre et al., PCCP 19, 17928, 2017). **IGMH** reparte a densidade calculada por Hirshfeld (Lu e Chen, J. Comput. Chem. 43, 539, 2022). A cor é sinal(λ₂)ρ, como no NCI. Isovalores usuais: 0,01 no IGM e 0,005 no IGMH. A superfície descreve contatos; não é uma energia.

## 36. Difração

O fator de espalhamento de cada átomo é a transformada de Fourier da sua densidade esférica, f(q) = ∫4πr²ρ(r) sen(qr)/(qr) dr. As densidades são as mesmas da partição de Hirshfeld. **Pó:** I ∝ m|F|² exp(−2B sen²θ/λ²)·(1 + cos²2θ)/(sen²θ cos θ), sem dispersão anômala. **Moléculas:** fórmula de Debye para raios X; para elétrons, amplitude de Mott–Bethe (Z − f)/s² e sM(s) = s·I_mol/I_at, com exp(−l²s²/2) em cada par. As amplitudes l vêm dos modos normais na temperatura escolhida. O grupo espacial, as posições de Wyckoff e as células padrão vêm do spglib (Togo et al., STAM Methods 4, 2384822, 2024).

## 37. Superfície de Hirshfeld do cristal

Lugar em que a soma das densidades livres da molécula iguala a do resto do cristal, w = 1/2 (Spackman e Jayatilaka, CrystEngComm 11, 19, 2009). di e de são as distâncias ao núcleo mais próximo dentro e fora, e d_norm = (di − ri)/ri + (de − re)/re (McKinnon et al., Chem. Commun. 3814, 2007), com os raios de Bondi e H = 1,09 Å: vermelho abaixo da soma dos raios, branco nela, azul acima. A porcentagem de cada contato é a fração da área, com as duas direções somadas. As ligações X–H são levadas às distâncias de nêutrons, porque os raios X as encurtam; isso pode ser desligado. Índice de forma e curvatura seguem Koenderink. Estruturas com ocupação parcial são recusadas até que se escolha uma das posições.

## 38. Espectro rotacional

Os níveis vêm da diagonalização do Hamiltoniano do rotor assimétrico na base |J,K⟩, com distorção centrífuga simétrica opcional (D_J, D_JK, D_K). As intensidades seguem a convenção dos catálogos JPL e CDMS (Pickett et al., JQSRT 60, 883, 1998), em nm²·MHz, sem o peso do spin nuclear. As constantes são as da geometria de equilíbrio e costumam diferir das medidas, B₀, em cerca de 1 %. Para comparar com um catálogo, digite as constantes medidas.

## 39. Zona de Brillouin e superfície de Fermi

A primeira zona é a célula de Voronoi da origem na rede recíproca (com 2π). Pontos especiais e caminhos: Setyawan e Curtarolo, Comput. Mater. Sci. 49, 299 (2010), pelo ASE, em frações da base recíproca da célula indicada. A superfície de Fermi é a isosuperfície E = E_F das energias do arquivo BXSF, interpoladas por splines periódicas e cortadas nas faces da zona. A ocupação é a fração dos pontos da malha abaixo da energia escolhida. |∇E| é proporcional à velocidade de Fermi, sem unidade absoluta, porque os programas divergem na unidade dos vetores do BXSF.

## 40. Potencial médio, função trabalho e STM

A média planar é feita nos planos paralelos à superfície; a macroscópica segue Baldereschi, Baroni e Resta, PRL 61, 734 (1988). O potencial é mostrado como a energia de um elétron. A função trabalho é o patamar do vácuo menos o nível de Fermi, e só vale se os dois estiverem na mesma referência. As imagens de STM seguem Tersoff e Hamann, PRB 31, 805 (1985): a corrente é proporcional à densidade de estados local no centro da ponta. A forma da ponta não entra.

## 41. Elipsoides térmicos

Os valores do CIF (U, B ou β) passam da base recíproca para eixos cartesianos, e as operações de simetria os giram junto com os átomos. No PDB, valem os registros ANISOU e, em estruturas de difração, o fator B. O elipsoide de 50 % é a superfície que contém o núcleo metade do tempo: 1,5382 vez o desvio quadrático médio em cada eixo. Uma matriz não positiva definida não tem elipsoide, e o átomo fica como esfera.

Calculados dos modos normais, U = Σ ħ/(4πcν̃) coth(hcν̃/2k_BT) l lᵀ. Só entram as vibrações do cálculo: numa medida somam-se a translação e a libração da molécula e a desordem. Fônons de um só ponto q também não bastam para comparar com o cristal. O teste da ligação rígida é o de Hirshfeld, Acta Cryst. A32, 239 (1976).

## 42. Spin–órbita e cruzamento entre sistemas

O espectro com acoplamento e a composição dos estados são os impressos pelo ORCA. O módulo |V| soma os quadrados das três componentes ⟨T_m|H_SO|S⟩, soma que não depende da base escolhida. A constante usa a expressão não adiabática de Marcus: k = (2π/ħ)|V|²(4πλk_BT)^(−½) exp[−(ΔE + λ)²/(4λk_BT)], com |V|²/3 quando o tripleto é o estado de partida. ΔE é a diferença vertical do cálculo; para um valor melhor, use as energias adiabáticas na calculadora de Marcus. A energia de reorganização λ é escolhida por você. Quando ΔE é muito maior que λ, como em T₁ → S₀, as vibrações rápidas dominam e o valor fica subestimado em ordens de grandeza.

## 43. Proteínas

φ, ψ e ω seguem a convenção IUPAC-IUB. A estrutura secundária é a de Kabsch e Sander, Biopolymers 22, 2577 (1983): uma ligação de hidrogênio existe quando a energia eletrostática entre C=O e H–N fica abaixo de −0,5 kcal/mol, com o hidrogênio posto a 1,0 Å do N. Como no DSSP atual, a hélice π tem preferência sobre a α. A fita usa os registros HELIX e SHEET do arquivo e, sem eles, este critério. O diagrama de Ramachandran não traz contornos de regiões permitidas.

## 44. Energia livre

Na metadinâmica, F é o oposto da soma das gaussianas do arquivo HILLS, com o mesmo corte e a mesma forma do PLUMED. Numa simulação bem temperada, o PLUMED já grava as alturas multiplicadas por γ/(γ − 1). O histograma dá F = −k_BT ln P, com cada ponto pesado por exp(V/k_BT) quando há viés. O WHAM é o de Kumar et al., J. Comput. Chem. 13, 1011 (1992), com viés ½k(x − x₀)²; confira se a constante do seu programa tem o fator ½. O desvio mostrado é o da contagem de pontos: com amostras correlacionadas no tempo, o erro real é maior.

Uma superfície só vale depois de convergir: veja se a diferença entre as bacias parou de mudar e se o sistema passou várias vezes de uma para a outra.

## 45. Ligação em sólidos (COHP)

O COHP de Dronskowski e Blöchl (J. Phys. Chem. 97, 8617, 1993) reparte a energia das bandas entre pares de orbitais; o COOP reparte os elétrons, e o COBI (Müller et al., J. Phys. Chem. C 125, 7959, 2021) dá o índice de ligação. Os valores são os que o LOBSTER escreveu: o LQCViw não os recalcula. O integrado é o do ponto de energia mais próximo do nível de Fermi, somado sobre os spins. ICOHP de cálculos com bases ou pseudopotenciais diferentes não são comparáveis.

## 46. Massa efetiva

m* = ħ²/(d²E/dk²), no topo da valência e no fundo da condução, só ao longo das direções calculadas. Num ponto especial a banda é ajustada para cada lado por E₀ + ak² + bk⁴, com até quatro vizinhos; dentro de um trecho, por uma parábola. Bandas degeneradas aparecem separadas. Com pontos k distantes, a parábola deixa de valer e a massa sai errada: refaça o caminho mais fino perto do extremo.

## 47. Equação de estado

E(V) segue Birch–Murnaghan de terceira ordem (Phys. Rev. 71, 809, 1947), Murnaghan (PNAS 30, 244, 1944) ou Vinet (J. Phys. C 19, L467, 1986), por mínimos quadrados. B₀ é o módulo de compressão em P = 0 e B₀′ a derivada dele com a pressão. A transição entre fases é a pressão em que H = E + PV, por fórmula, fica igual nas duas, sem temperatura nem energia de ponto zero, e só é procurada entre as pressões que os dois cálculos cobrem. Use em todos os volumes o mesmo corte de energia e uma malha k equivalente.

## 48. Motores de cálculo

O LQCViw prepara as entradas, executa o programa instalado e lê o que ele escreveu. Quando um programa falta, o comando informa como instalá-lo. Nenhum resultado é simulado. Referências a citar:

- GFN2-xTB: Bannwarth, Ehlert e Grimme, JCTC 15, 1652 (2019). CREST: Pracht, Bohle e Grimme, PCCP 22, 7169 (2020).
- PySCF: Sun et al., J. Chem. Phys. 153, 024109 (2020). geomeTRIC: Wang e Song, J. Chem. Phys. 144, 214108 (2016).
- MMFF94: Halgren, J. Comput. Chem. 17, 490 (1996). UFF: Rappé et al., JACS 114, 10024 (1992). RDKit ETKDGv3: Wang et al., J. Chem. Inf. Model. 60, 2044 (2020).
- ORCA e Gaussian: conforme a licença e as instruções de cada programa.

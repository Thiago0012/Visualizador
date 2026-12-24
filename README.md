# LQCViw

Programa para abrir, ver, editar e analisar estruturas e cálculos de química computacional, feito para o Laboratório de Química Computacional (LQC). É gratuito e funciona no próprio computador, sem enviar dados para fora.

![LQCViw com as vibrações de um cálculo do ORCA](imagens/vibracoes.png)

## Baixar a versão 1.0.0b12

| Sistema | Arquivo | Tamanho |
|---|---|---|
| **Windows 10 e 11** (64 bits) | [**Baixar para Windows**](https://github.com/Thiago0012/Visualizador/releases/download/v1.0.0b12/LQCViw-1.0.0b12-windows.exe) | 209 MB |
| **Ubuntu 24.04, 26.04 e 26.10** (64 bits) | [**Baixar para Ubuntu**](https://github.com/Thiago0012/Visualizador/releases/download/v1.0.0b12/lqcviw_1.0.0b12_amd64.deb) | 155 MB |

[Todas as versões](https://github.com/Thiago0012/Visualizador/releases)

O Python e o xTB já vêm dentro dos dois instaladores. Não é preciso instalar mais nada para começar.

## Instalar

### Windows

1. Abra o arquivo baixado. Não é preciso senha de administrador.
2. O instalador ainda não tem assinatura digital. Se aparecer "O Windows protegeu o computador", clique em **Mais informações** e em **Executar assim mesmo**.
3. Siga os passos e abra o LQCViw pelo menu Iniciar.

Para remover: Configurações, Aplicativos, LQCViw.

### Ubuntu

Abra o terminal na pasta em que o arquivo foi baixado e use:

```sh
sudo apt install ./lqcviw_1.0.0b12_amd64.deb
```

Depois, abra o LQCViw pelo menu de aplicativos ou com o comando `lqcviw`. Para remover: `sudo apt remove lqcviw`.

### Atualizar

Feche o programa e instale a versão nova por cima. Seus projetos e cálculos não são apagados.

## Começar

O botão **Exemplos**, na tela inicial, abre cálculos prontos. Para os seus, use **Arquivos, Abrir** ou arraste o arquivo para a janela. Quando um cálculo está em vários arquivos, use **Arquivos, Abrir cálculo completo**.

Lê ORCA, Gaussian, xTB, CREST, PySCF, VASP, Quantum ESPRESSO, CP2K, LAMMPS, GAMESS, NWChem, Psi4 e outros.

## O que saber

- É uma versão de testes (beta). Confira resultados importantes no arquivo original do cálculo.
- No Windows, foi testada em um Windows Server 2025 sem placa de vídeo. Falta conferir em computadores com Windows 10 e 11.
- O CREST não tem versão para Windows. ORCA e Gaussian não acompanham o programa, porque têm licença própria.

## Licenças

A licença do LQCViw ainda será definida pelo laboratório. As bibliotecas e os programas incluídos têm licenças próprias, listadas em [Componentes de terceiros](LICENCAS.md).

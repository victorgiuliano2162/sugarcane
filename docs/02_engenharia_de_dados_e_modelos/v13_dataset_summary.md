# Resumo do Manifesto `v13` (`D1 + D2-B1`, 6 classes, Anti-Leakage)

**Gerado por:** [`scripts/prepare_dataset_v13.py`](../../scripts/prepare_dataset_v13.py)  
**Seed:** `42` | **Hamming máximo `dHash`:** `2` | **Split:** `80/10/10` por cluster

## 1. Auditoria de Deduplicação

| Etapa | Quantidade |
| :--- | ---: |
| Imagens brutas `D1 + D2-B1` | `22527` |
| Erros de leitura `D1 + D2-B1` | `0` |
| Duplicatas exatas `MD5` removidas (`D1 + D2-B1`) | `1212` |
| Imagens únicas `D1 + D2-B1` (após `MD5`) | `21315` |
| Clusters `dHash (H <= 2)` formados | `19455` |
| Clusters cruzando `D1 × D2` | `4` |
| Clusters cruzando classes diferentes | `93` |
| Imagens brutas `D2-B2/B3` (OOD) | `4147` |
| Duplicatas exatas `MD5` internas ao OOD removidas | `544` |
| OOD removidas por colisão `MD5` com in-domain | `137` |
| OOD removidas por colisão `dHash <= 2` com in-domain | `52` |
| **Total `ood_test` final** | **`3414`** |

## 2. Distribuição por `(Split, Classe, Origem)`

| Classe | `train` (`D1`) | `train` (`D2`) | `val` (`D1`) | `val` (`D2`) | `test` (`D1`) | `test` (`D2`) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BacterialBlights` | 3834 | 0 | 484 | 0 | 482 | 0 | **4800** |
| `Healthy` | 2355 | 337 | 292 | 48 | 301 | 45 | **3378** |
| `Mosaic` | 1932 | 482 | 254 | 72 | 242 | 68 | **3050** |
| `RedRot` | 2486 | 0 | 314 | 0 | 308 | 0 | **3108** |
| `Rust` | 2264 | 211 | 268 | 35 | 284 | 28 | **3090** |
| `Yellow` | 2400 | 700 | 296 | 102 | 290 | 101 | **3889** |
| **Total** | **15271** | **1730** | **1908** | **257** | **1907** | **242** | **21315** |

## 3. Subpastas no `ood_test` (`D2-B2/B3`, 100% fora do treino)

| Subpasta `D2` | Imagens |
| :--- | ---: |
| `Diseases/Banded Chlorosis` | `319` |
| `Diseases/Brown Spot` | `1376` |
| `Diseases/Grassy shoot` | `346` |
| `Diseases/Pokkah Boeng` | `296` |
| `Diseases/Sett Rot` | `652` |
| `Diseases/smut` | `176` |
| `Dried Leaves` | `249` |

## 4. Verificação Anti-Leakage

- `0` clusters `dHash` cruzam `train × val`, `train × test` ou `val × test`.
- `0` hashes `MD5` cruzam `train/val/test` entre si ou com `ood_test`.
- `D2` no split `test` (`D2_B1_test`): **`242`** imagens nunca vistas no treino.
- `D1` no split `test` (`D1_test`): **`1907`** imagens nunca vistas no treino.

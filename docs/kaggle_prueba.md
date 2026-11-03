# Prueba de humo en Kaggle con GPU T4 gratuita

Esta guía explica cómo ejecutar en Kaggle el notebook
`notebooks/kaggle_smoke_test.ipynb` (o el script equivalente
`scripts/kaggle_smoke_test.py`), que prueba los módulos:

- **`tc_organ_volumes`**: segmentación de TC con TotalSegmentator y volumen
  de cada órgano en cm³.
- **`rx_chest`**: clasificación multipatología de radiografía de tórax con
  TorchXRayVision (DenseNet `densenet121-res224-all`).

> ⚠️ **Solo datos públicos.** La prueba descarga únicamente imágenes de
> ejemplo públicas. **Nunca subas datos de pacientes reales a Kaggle**, ni
> siquiera "para probar". Esta herramienta es de investigación: **no es un
> dispositivo médico** y sus resultados no deben usarse para decisiones
> clínicas sin revisión de un radiólogo.

## Datos y pesos que se usan

| Qué | Archivo | Origen | Licencia |
|---|---|---|---|
| TC de ejemplo | `example_ct.nii.gz` (TC de cuerpo entero remuestreado a 3 mm, ~2 MB) | `tests/reference_files` del repo de [TotalSegmentator](https://github.com/wasserth/TotalSegmentator), proveniente del dataset público TotalSegmentator (Zenodo) | Apache-2.0 / CC-BY-4.0 |
| RX de ejemplo | `00000001_000.png` (RX tórax PA, 512×512) | `tests/` del repo de [TorchXRayVision](https://github.com/mlmed/torchxrayvision), imagen del dataset público NIH ChestX-ray14 | Apache-2.0 / CC0 |
| Pesos TC | tarea `total_fast` (o `total` con `--full`) | descarga oficial de TotalSegmentator (`totalseg_download_weights`) | Apache-2.0 (tarea `total`) |
| Pesos RX | `densenet121-res224-all` | descarga oficial de TorchXRayVision | Apache-2.0 |

Los datos se descargan desde un *commit* fijo de GitHub y se verifican con
SHA-256 (ver `SAMPLES` en `scripts/kaggle_smoke_test.py`), así que siempre se
prueba exactamente el mismo archivo.

## Requisitos previos

1. Una cuenta en [kaggle.com](https://www.kaggle.com).
2. **Verificar el teléfono** de la cuenta (*Settings → Phone verification*).
   Sin esto Kaggle no permite activar la GPU ni el acceso a Internet en los
   notebooks.
3. La cuota gratuita de GPU es de unas 30 h/semana; esta prueba consume
   pocos minutos.

## Paso 1: subir el notebook a Kaggle

Opción A — importar el archivo:

1. Ve a **Code → New Notebook**.
2. Menú **File → Import Notebook** y sube `notebooks/kaggle_smoke_test.ipynb`
   (desde tu equipo, o pegando la URL de GitHub del archivo si el repo es
   público).

Opción B — desde GitHub (repo público): **File → Import Notebook → GitHub**
y elige `memo-rmx/medimg-qa` → `notebooks/kaggle_smoke_test.ipynb`.

## Paso 2: activar la GPU y el acceso a Internet

En el panel derecho del notebook (**Settings**, o el menú **⋮ → Accelerator**):

1. **Accelerator → GPU T4 x2** (o *GPU T4*). No elijas *P100* ni *TPU*: la
   prueba está pensada para la T4 (16 GB), que es la que interesa medir.
2. **Internet → On** (necesario para `pip install`, clonar el repo y
   descargar datos y pesos).
3. Opcional: **Persistence → Files only** para conservar los pesos entre
   sesiones.

Comprueba que quedó activa ejecutando la celda de la sección 3
(`nvidia-smi` debe mostrar `Tesla T4`).

## Paso 3: dar acceso al código del repositorio

La primera celda obtiene el código de `medimg-qa` de una de estas formas, en
este orden:

- **Repo subido como Dataset** (recomendado si el repo es privado): descarga
  un ZIP del repo, créalo como Dataset privado en Kaggle (**Datasets → New
  Dataset**) y añádelo al notebook con **Add Input**. La celda lo detecta en
  `/kaggle/input/` y lo copia a `/kaggle/working/medimg-qa`. Es código, no
  contiene datos de pacientes.
- **Repo privado con token**: en **Add-ons → Secrets** crea un secreto
  llamado `GITHUB_TOKEN` (token de solo lectura del repo) y actívalo para el
  notebook. La celda clona con ese token.
- **Repo público**: clona `https://github.com/memo-rmx/medimg-qa.git` sin
  token. Cambia `BRANCH` si quieres probar otra rama.

## Paso 4: ejecutar

Pulsa **Run All** (o ejecuta celda por celda). El notebook:

1. Instala dependencias (`TotalSegmentator`, `torchxrayvision`, `pydicom`,
   `nibabel` y este paquete con `pip install -e`). `torch` ya viene en la
   imagen de Kaggle.
2. Muestra la GPU (`nvidia-smi` y `torch.cuda`).
3. Descarga los datos públicos de ejemplo y los pesos de ambos modelos.
4. Ejecuta `tc_organ_volumes` y muestra la tabla de volúmenes por órgano
   (cm³) y una superposición de la segmentación.
5. Ejecuta `rx_chest` y muestra las probabilidades por patología.
6. Repite `rx_chest` vía el CLI: `medimg-kaggle run-module --module rx_chest ...`.
7. Resume tiempos (segundos por módulo) y memoria pico de GPU (MB), y guarda
   todo en `/kaggle/working/smoke/smoke_results.json`.

Ambos módulos se ejecutan con `medimg_kaggle.modules.run_module`, el mismo
punto de entrada que usa el runner de Kaggle (`kaggle/runner_template.py`).

### Alternativa: script en una sola celda

```bash
python /kaggle/working/medimg-qa/scripts/kaggle_smoke_test.py
```

Opciones útiles:

| Opción | Efecto |
|---|---|
| `--skip-install` | no ejecuta `pip install` (si ya instalaste las dependencias) |
| `--only tc` / `--only rx` | ejecuta solo un módulo |
| `--full` | TotalSegmentator a 1,5 mm (más lento y más memoria; por defecto `fast`, 3 mm) |
| `--via cli` | ejecuta los módulos con `medimg-kaggle run-module` en un subproceso |
| `--device cpu` | fuerza CPU (útil para comparar tiempos) |
| `--work-dir RUTA` | carpeta de datos y salidas (por defecto `/kaggle/working/smoke`) |

El script devuelve código 0 si ambos módulos terminaron bien y 1 si alguno
falló (el error queda en `smoke_results.json`).

## Resultados esperados (orientativos)

- `tc_organ_volumes`: decenas de estructuras con volumen en cm³ (hígado,
  pulmones, vértebras, etc.). Con GPU T4 y `fast`, del orden de 1 minuto la
  primera vez (incluye inicialización); en CPU, varios minutos.
- `rx_chest`: 18 probabilidades (Atelectasis, Cardiomegaly, Effusion, …) en
  pocos segundos. Son salidas de un modelo de investigación, **no
  diagnósticos**.
- Memoria pico de GPU: la reporta `torch.cuda.max_memory_allocated()` por
  módulo (con `--via cli` no se mide, porque corre en otro proceso).

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| `nvidia-smi no disponible` / `cuda_available: False` | Activa *Accelerator → GPU T4* y reinicia la sesión. |
| Errores de red en `pip install` o al descargar | Activa *Internet → On* (requiere teléfono verificado). |
| `SHA-256 no coincide` | El archivo descargado no es el esperado; no lo uses. Revisa la URL o vuelve a intentarlo. |
| `git clone` pide credenciales | El repo es privado: usa la opción Dataset o el secreto `GITHUB_TOKEN`. |
| Conflictos de versiones al instalar | Reinicia el kernel (*Run → Restart*) tras la celda de instalación y continúa desde la sección 3. |

## Pruebas locales (sin GPU)

Las pruebas de `tests/test_kaggle_smoke.py` validan el script, el notebook y
el CLI `run-module` con *mocks*, sin red, sin GPU y sin pesos:

```bash
python -m pytest -q tests/test_kaggle_smoke.py
```

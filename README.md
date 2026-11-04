# medimg-kaggle

Puente entre el catálogo de modelos de **[MedMLX](https://github.com/MedMLX/medmlx)**
(implementaciones nativas en MLX para Apple Silicon) y sus **implementaciones
originales en PyTorch/upstream**, para poder ejecutarlas como trabajos (jobs)
en GPUs de Kaggle, ya que MLX solo corre en Apple Silicon y el equipo trabaja
en Windows/Linux.

## Propósito

MedMLX empaqueta ~19 modelos de imagen médica (TotalSegmentator, nnU-Net v2,
MedSAM2, SynthSeg, VISTA-3D, etc.) convertidos a MLX. Este proyecto:

1. Documenta, en `models/catalog.yaml`, de qué repositorio/implementación
   PyTorch original proviene cada modelo MedMLX, sus pesos, su licencia y
   cómo instalarlo.
2. Provee adaptadores Python (`src/medimg_kaggle/adapters/`) con una interfaz
   común (`Adapter.run(input_path, output_dir, **opts) -> RunResult`) para
   ejecutar esas implementaciones originales. Hoy hay un adaptador real para
   **TotalSegmentator**; el resto son *stubs* que indican explícitamente qué
   falta portar (`StubAdapter`, ver `adapters/stubs.py`).
3. Genera y envía trabajos a Kaggle (`kaggle/`, `src/medimg_kaggle/jobs.py`,
   `cli.py`) para correr un modelo sobre un dataset de Kaggle en una GPU
   remota, sin necesitar Apple Silicon.
4. Expone opcionalmente un servidor MCP (`mcp_server.py`) para que un agente
   de IA liste modelos y envíe trabajos.

## Estructura

```
models/catalog.yaml          catálogo: 21 entradas (19 paquetes MedMLX + MedGemma + reason-ct-tools)
src/medimg_kaggle/
  adapters/
    base.py                  interfaz Adapter / RunResult
    totalsegmentator.py       adaptador real (llama a la API Python de TotalSegmentator)
    stubs.py                  StubAdapter genérico para el resto de modelos
  catalog.py                  carga y consulta models/catalog.yaml
  jobs.py                      generate_job / push_job / job_status
  cli.py                        `medimg-kaggle list-models|generate-job|push-job|job-status`
  mcp_server.py                servidor MCP opcional (list_models, submit_job, job_status)
kaggle/
  runner_template.py          plantilla del script que corre dentro del kernel de Kaggle
  kernel-metadata.json         plantilla de metadata del kernel (GPU e internet habilitados)
tests/                         pruebas con mocks (sin credenciales, sin red, sin pesos reales)
```

## Instalación

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Para correr TotalSegmentator de verdad (requiere PyTorch + GPU/CPU):
pip install -e ".[totalseg]"
# Para el servidor MCP opcional:
pip install -e ".[mcp]"
```

## Uso con Kaggle

1. Revisa `models/catalog.yaml` para elegir el `id` del modelo que quieres
   correr y confirmar su licencia (ver sección de licencias abajo).
2. Sube tus imágenes (NIfTI `.nii.gz` o carpetas DICOM, **ya des-identificadas**)
   como un dataset privado de Kaggle.
3. Genera el trabajo:

   ```sh
   medimg-kaggle generate-job --model totalsegmentator \
     --dataset tu_usuario/tu-dataset-de-ct --out jobs/mi-trabajo
   ```

   Esto crea `jobs/mi-trabajo/` con `runner.py`, `kernel-metadata.json`, una
   copia de este paquete y del catálogo, listos para subirse como un kernel
   de Kaggle con GPU e internet habilitados (para descargar pesos del modelo
   si hacen falta).

4. Revisa el job generado y, cuando estés conforme, envíalo:

   ```sh
   medimg-kaggle push-job jobs/mi-trabajo --execute
   ```

   **Por defecto `push-job` hace un *dry run*** (no ejecuta nada, solo
   muestra el comando `kaggle kernels push -p ...`). Hace falta `--execute` y
   tener configuradas las credenciales de la CLI de Kaggle (`~/.kaggle/kaggle.json`)
   para que realmente se suba y corra.

5. Consulta el estado:

   ```sh
   medimg-kaggle job-status tu_usuario/mi-trabajo
   ```

6. Dentro del kernel, `runner.py` recorre `/kaggle/input/<dataset>` buscando
   archivos `*.nii.gz`/`*.nii` y carpetas DICOM, corre el adaptador del
   modelo sobre cada uno, y escribe las salidas más un `manifest.json` en
   `/kaggle/working/outputs`. Cada caso se identifica con un seudónimo
   `file-<HMAC>` (también nombre de su carpeta de salida) y los errores se
   exportan saneados, sin rutas ni traceback (ver `docs/contrato_comun.md`).

### Modelos sin adaptador real todavía

Para cualquier `id` del catálogo que no sea `totalsegmentator`, el adaptador
es un `StubAdapter`: lanza `NotImplementedError` con el repositorio upstream y
el comando `pip install` necesario para portarlo. Esto es intencional: cada
modelo nuevo requiere revisar su licencia e implementación antes de
automatizarlo.

## Advertencias importantes

- **Ningún dato de paciente real debe salir de la clínica sin
  des-identificación completa** (eliminar metadatos DICOM identificables,
  nombres, fechas, UIDs vinculables, etc.) antes de subirlo a un dataset de
  Kaggle, que es una plataforma externa.
- **Cada modelo tiene su propia licencia**, documentada en
  `models/catalog.yaml` (`license_code`, `license_weights`, `license_flags`).
  Antes de usar un modelo, en especial en un contexto comercial o clínico,
  verifica si está marcado como `non_commercial` (uso no comercial/académico
  solamente), `gated` (requiere solicitar acceso, p. ej. SAM 3 o MedGemma) o
  `custom` (términos propios que hay que leer, p. ej. licencias de NVIDIA o
  Microsoft Research). Los campos marcados `unknown` no deben asumirse como
  permisivos: verifícalos en la fuente antes de usarlos.
- **Estas herramientas son para investigación y educación.** Ningún resultado
  (segmentación, detección, reporte generado, síntesis) debe usarse para
  decisiones clínicas sin **revisión humana por personal cualificado**. Los
  modelos no están validados clínicamente a través de este puente.

## Pruebas

```sh
pytest tests/ -q
```

Las pruebas usan mocks (módulo `totalsegmentator` simulado, `subprocess`
simulado) y, si `numpy`/`nibabel` están instalados, un NIfTI sintético
mínimo; nunca requieren credenciales de Kaggle ni pesos de modelos reales.


## Sistema de QA / segunda opinión (soporte)

> **Aviso:** esto es una herramienta de **apoyo para investigación y control de calidad**. **No es un dispositivo médico**, no está validado clínicamente ni aprobado por ninguna autoridad sanitaria, y **no reemplaza el criterio del radiólogo**: todo resultado debe ser revisado por un radiólogo antes de cualquier uso. Ningún estudio ni informe real sale de la clínica sin **desidentificación** previa (DICOM y texto). Respete la licencia de cada modelo (`license_flags`: `non_commercial`, `gated`, `custom` = revisar términos).

- Catálogo por modalidad: `models/catalog/{tc,rm,rx,mg,eco,common}.yaml` (las 21 entradas de MedMLX + nuevas; lo no verificado figura como `unknown`).
- Candidatos agregados el 2026-11-03, **en modo pruebas** (`default_enabled: true`, sin `gated`/`non_commercial`; la licencia queda solo como nota informativa en `license_sources`, con `license_verified` y la evidencia en `notes`). **Revisar la licencia de cada uno antes de producción.**

  | id | Archivo | Uso | Licencia leída (evidencia) |
  |---|---|---|---|
  | `ark_plus` | rx | RX tórax, modelo fundacional | ASU, solo académica y no comercial; pesos por formulario (LICENSE del repo) |
  | `rad_dino` | rx | RX, encoder de features | Investigación de Microsoft según el pedido; **no verificada** (huggingface.co inaccesible) |
  | `chexzero` | rx | RX tórax zero-shot | MIT el código (LICENSE); pesos entrenados con MIMIC-CXR |
  | `merlin` | tc | TC abdomen | MIT (LICENSE); tarjeta de HF sin verificar |
  | `ct_fm` | tc | TC, extractor de features (requiere cabeza de tarea) | MIT el código de GitHub; Apache-2.0 de los pesos en HF sin verificar |
  | `sybil` | tc | TC tórax de baja dosis, riesgo de cáncer de pulmón | MIT (LICENSE.txt) |
  | `nndetection` | tc | TC y RM, detección 3D | Apache-2.0 principal + otras por archivo (LICENSES/) |
  | `sam_med3d` | tc | TC y RM, segmentación interactiva | Apache-2.0 (LICENSE) |
  | `echoprime` | eco | ECO, modelo fundacional | Académica de Cedars-Sinai, no comercial (LICENSE) |
- Registro de módulos: `models/modules.yaml` (prioridad P1: TC, RX tórax, QA técnico y de informes; P2: RM, MG y resto de RX; P3: ECO).
- Implementados: `tc_organ_volumes` (TotalSegmentator + volúmenes), `rx_chest` (TorchXRayVision), `common_technical_qa` (cabeceras DICOM de **todas** las instancias del estudio vs orden: modalidad, región, lateralidad, descripción de serie por serie; consistencia de StudyInstanceUID/modalidad; `order_compared=false` si no hay orden), `common_prior_comparison` (comparación genérica actual vs previo sobre hallazgos/mediciones estructurados en JSON: nuevo/resuelto/aumentado/disminuido/estable, tiempo de duplicación de volumen; previo vía `<caso>.prior.json`), `common_license_audit` (verificación de licencias de pesos de todo el catálogo: `license_source` con URL, registro **informativo** de `non_commercial`/`gated`/`research_only` vía `qa.license_audit`: ningún modelo se bloquea por licencia), `common_report_qa` (reglas sobre texto desidentificado en español: lateralidad derecho/izquierdo, hallazgos críticos sin constancia de comunicación, pregunta clínica respondida; gancho LLM desactivado por defecto).
- Kaggle: `medimg-kaggle generate-job --module rx_chest --dataset usuario/ds --out jobs/x`; el runner enruta por `Modality` DICOM (CT→tc, MR→rm, CR/DX→rx, MG→mg, US→eco) y marca como `skipped` lo que no corresponde.
- **Contrato común** de todos los módulos (identidad pseudonimizada, pseudonimización antes de exportar, registro informativo de licencias (ningún modelo se bloquea por licencia)): ver [`docs/contrato_comun.md`](docs/contrato_comun.md).
- CLI: `medimg-kaggle list-modules`. MCP: `list_modules`, `run_qa(module, study, dry_run=True)`.

| Módulo | Modalidad | Prioridad | Estado | Modelos |
|---|---|---|---|---|
| `tc_organ_volumes` | tc | P1 | implemented | totalsegmentator |
| `tc_lung_nodules` | tc | P1 | stub | lung-nodule |
| `tc_critical` | tc | P1 | stub | rsna_ich, rsna_pe, rsna_pneumothorax |
| `tc_cac` | tc | P1 | stub | coronary_calcium |
| `tc_bmd` | tc | P1 | stub | opportunistic_bmd |
| `rx_chest` | rx | P1 | implemented | torchxrayvision |
| `common_technical_qa` | common | P1 | implemented | — |
| `common_report_qa` | common | P1 | implemented | — |
| `rm_synthseg_volumetry` | rm | P2 | stub | synthseg |
| `rm_brain_tumor` | rm | P2 | stub | segresnet |
| `rm_prostate_pirads` | rm | P2 | stub | picai_baseline |
| `rm_ms_lesions` | rm | P2 | stub | ms_lesion_seg |
| `mg_density` | mg | P2 | stub | mg_density_model |
| `mg_mass_calc` | mg | P2 | stub | mg_mass_calc_model |
| `mg_prior_comparison` | mg | P2 | stub | — |
| `rx_tubes_lines` | rx | P2 | stub | tube_line_position |
| `rx_fracture` | rx | P2 | stub | fracture_detection_rx |
| `rx_bone_age` | rx | P2 | stub | rsna_bone_age |
| `rx_cobb` | rx | P2 | stub | cobb_angle_rx |
| `rx_leg_length` | rx | P2 | stub | leg_length_rx |
| `rx_knee_kl` | rx | P2 | stub | knee_kl_rx |
| `rx_ped_acetabular` | rx | P2 | stub | ped_acetabular_rx |
| `common_prior_comparison` | common | P2 | implemented | — |
| `common_license_audit` | common | P2 | implemented | — |
| `eco_technical_qa` | eco | P3 | implemented | — |
| `eco_thyroid_tirads` | eco | P3 | implemented (requiere pesos locales) | thyroid_tirads_model (TRFE+) |
| `eco_echo_ef` | eco | P3 | implemented (requiere pesos locales) | echonet_dynamic |

### ECO (ecografía, P3, baja madurez)

- `eco_technical_qa`: reglas sobre **todas** las imágenes DICOM US del estudio (orden, `BurnedInAnnotation` = posible PHI en píxeles, calibración física, transductor/preset, cine con `FrameTime`, heurísticas de calidad de imagen).
- `eco_thyroid_tirads`: segmentación del nódulo con TRFE+ (upstream PyTorch) → tamaño y forma *taller-than-wide* + calculadora ACR TI-RADS por reglas (`qa/tirads.py`); compara con el TR informado (`reported_tirads`). Composición, ecogenicidad, márgenes y focos ecogénicos deben aportarse (`tirads_features`); si faltan, el TR es una cota inferior.
- `eco_echo_ef`: FEVI con EchoNet-Dynamic (`r2plus1d_18`, clips de 32 frames, periodo 2) sobre cine apical 4 cámaras; compara con la FE informada (`reported_ef`, tolerancia 10 puntos).
- Antes de inferir se valida que la entrada DICOM sea **un solo estudio y un solo paciente** (`StudyInstanceUID` y `PatientID`: si se mezclan valores distintos se rechaza; si faltan o están vacíos no se ignoran, se marca `identity.status="missing"` con una advertencia) y la **adquisición correcta** (US de tiroides; cine apical 4 cámaras por `ViewCodeSequence`/descripciones). Las entradas `.npy`/`.avi` requieren `acquisition="thyroid"|"a4c"`; `skip_acquisition_check=True` lo omite pero queda registrado.
- Las salidas ECO **no contienen rutas, nombres de archivo, `StudyInstanceUID` ni `PatientID` en claro** (tampoco en los mensajes de error): se exportan seudónimos HMAC-SHA256 (`file-<16hex>`, `st-<16hex>`, `pt-<16hex>`; `source_pseudo_id` e `identity` en los adaptadores, `file_pseudo_id` por archivo en `eco_technical_qa`). La clave sale de `MEDIMG_PSEUDO_KEY` (seudónimos estables entre ejecuciones) o, si no existe, de una clave efímera por proceso; misma fórmula que el contrato común. Las entradas `.npy`/`.avi` quedan con `identity.status="unverified"`. El campo `weights` de la salida tampoco lleva la ruta de los pesos: es `<id del modelo>:sha256-<16 hex del contenido>` (y la fuente de normalización del sidecar se indica como `<weights>.norm.json`).
- Contrato común: `eco_common` usa `contract.pseudonymize`; los resultados de `eco_technical_qa`, `eco_thyroid_tirads`, `eco_echo_ef` y de los adaptadores `thyroid_tirads_model`/`echonet_dynamic` tienen esquema en `export.MODULE_SCHEMAS`/`ADAPTER_SCHEMAS` (allowlist del manifest).
- Con `BurnedInAnnotation=YES` el caso se marca (`phi_risk`, `pixel_export_blocked`) y no se exportan máscaras ni otros derivados de píxeles; el runner de Kaggle lo refleja en `manifest.json`.
- EchoNet-Dynamic exige la **media/desviación estándar del set de entrenamiento** (upstream no las guarda en el checkpoint): `mean=`/`std=`, `MEDIMG_ECHONET_MEAN`/`MEDIMG_ECHONET_STD` o `<pesos>.norm.json`. No se normaliza con las estadísticas del propio cine. Los clips se procesan por lotes (generador) y los pesos se cargan con `torch.load(weights_only=True)`.
- Carga de pesos (`eco_common.safe_torch_load`, EchoNet y TRFE-Net+): siempre `weights_only=True`. Los escalares y arrays de numpy se permiten con su nombre de numpy 1.x (`numpy.core.multiarray.*`) y de numpy 2.x (`numpy._core.multiarray.*`), así que los checkpoints de EchoNet cargan con numpy>=2 **sin re-guardarlos**. Si `torch.load` rechaza un zip (p. ej. `Expected hasRecord('version')` con los pesos TRFE-Net+ re-comprimidos, o un zip que envuelve el `.pth`), se repara una copia temporal: una sola carpeta raíz más el registro `version`, o se extrae el checkpoint interno. Un archivo TorchScript se carga con `torch.jit.load(...).state_dict()`. El archivo original nunca se modifica.
- **Licencias solo informativas (2026-11-04)**: los dos modelos están habilitados por defecto, sin opt-in (`allow_restricted_weights`/`MEDIMG_ALLOW_RESTRICTED_WEIGHTS` ya no existen) ni `MEDIMG_ENABLE_MODELS`/`MEDIMG_ALLOW_*`. Los términos quedan como registro en el catálogo (`license_flags`) y en la salida (`license_note`, `license_notices`): EchoNet-Dynamic tiene código "all rights reserved" y datos bajo DUA no comercial; los pesos de TRFE+/TN3K no declaran licencia. Revísalos antes de cualquier uso comercial o clínico. Hacen falta rutas locales a los pesos (`MEDIMG_ECHONET_WEIGHTS`; `MEDIMG_TRFE_REPO` + `MEDIMG_TRFE_WEIGHTS`); nunca se descargan automáticamente.

## Dictado radiológico en español (ElevenLabs Scribe)

Módulo `medimg_qa.dictation` (`src/medimg_qa/dictation/`): convierte un audio
de dictado en un **borrador** de informe estructurado en JSON.

> **Aviso:** la salida es siempre un borrador (`"draft": true`) que **requiere
> validación y firma del radiólogo**. No es un dispositivo médico. El audio se
> envía a ElevenLabs, un servicio externo: no dictes nombres, documentos,
> fechas de nacimiento ni otros datos identificables del paciente.

Flujo:

1. `asr.py` — cliente de `POST https://api.elevenlabs.io/v1/speech-to-text`
   (solo biblioteca estándar). La API key se lee de `ELEVENLABS_API_KEY`
   (nunca la guardes en el repo). Envía `language_code=es`, el modelo
   (`scribe_v2` por defecto; si la API lo rechaza con HTTP 400/404/422 se
   reintenta con `scribe_v1`) y `keyterms` desde
   `src/medimg_qa/dictation/keyterms_es.yaml` (editable; se valida al cargar:
   máx. 100 términos de hasta 50 caracteres y 5 palabras). Por precaución,
   `keyterms` solo se envía a `scribe_v2` (`KEYTERM_MODELS` en `asr.py`).
2. `commands.py` — reglas determinísticas: `punto` → `.`, `coma` → `,`,
   `dos puntos` → `:`, `punto y coma` → `;`, `punto y aparte` → `.` + párrafo,
   `nuevo párrafo` → párrafo, `nueva línea`, `abrir/cerrar paréntesis`.
   Números dictados → dígitos con coma decimal (`cuatro coma dos` → `4,2`,
   `cero coma cero cinco` → `0,05`, `treinta y dos` → `32`). `un`/`una`/`uno`
   aislados no se convierten (`un nódulo` queda igual). Si el ASR ya puso
   puntuación junto a un comando, no se duplica.
3. `structurer.py` — secciones `indicacion`, `tecnica`, `hallazgos`,
   `impresion`, `recomendacion`, usando como anclas los encabezados
   *Indicación, Técnica, Hallazgos, Impresión, Recomendación* (con o sin
   tilde, singular o plural) seguidos de `:` o al inicio de línea/oración. El
   texto antes del primer encabezado queda en `sin_seccion`.
4. `schema.py` — `ReportDraft` (dataclass) con las secciones, `texto`,
   `transcripcion`, `modelo_asr`, `draft: true`,
   `requiere_firma_radiologo: true`, `aviso` y `advertencias` (p. ej.
   hallazgos o impresión vacíos).

Uso:

```sh
export ELEVENLABS_API_KEY=...   # en tu entorno, no en el repo
python -m medimg_qa.dictation audio.mp3 --out informe.json
# opciones: --model scribe_v2 --fallback-model scribe_v1 --language es --keyterms mis_terminos.yaml
# sin API (re-estructurar una transcripción ya hecha):
python -m medimg_qa.dictation audio.mp3 --transcript transcripcion.txt --out informe.json
```

Ejemplo de dictado: «hallazgos dos puntos nódulo de cuatro coma dos
centímetros punto y aparte impresión dos puntos …» →
`"hallazgos": "Nódulo de 4,2 centímetros."`.

Pruebas: `tests/test_dictation.py` simula la API (sin red) y usa un dictado
**inventado** de radiografía de tórax en `tests/fixtures/dictation/`.

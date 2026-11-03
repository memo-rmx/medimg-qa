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
- Implementados: `tc_organ_volumes` (TotalSegmentator + volúmenes), `rx_chest` (TorchXRayVision), `common_technical_qa` (cabeceras DICOM de **todas** las instancias del estudio vs orden: modalidad, región, lateralidad, descripción de serie por serie; consistencia de StudyInstanceUID/modalidad; `order_compared=false` si no hay orden), `common_prior_comparison` (comparación genérica actual vs previo sobre hallazgos/mediciones estructurados en JSON: nuevo/resuelto/aumentado/disminuido/estable, tiempo de duplicación de volumen; previo vía `<caso>.prior.json`), `common_license_audit` (verificación de licencias de pesos de todo el catálogo: `license_source` con URL, modelos `non_commercial`/`gated` deshabilitados por defecto vía `qa.license_audit.ensure_model_allowed`, salvo `MEDIMG_ALLOW_NON_COMMERCIAL=1` / `MEDIMG_ALLOW_GATED=1`), `common_report_qa` (reglas sobre texto desidentificado en español: lateralidad derecho/izquierdo, hallazgos críticos sin constancia de comunicación, pregunta clínica respondida; gancho LLM desactivado por defecto).
- Kaggle: `medimg-kaggle generate-job --module rx_chest --dataset usuario/ds --out jobs/x`; el runner enruta por `Modality` DICOM (CT→tc, MR→rm, CR/DX→rx, MG→mg, US→eco) y marca como `skipped` lo que no corresponde.
- **Contrato común** de todos los módulos (identidad pseudonimizada, pseudonimización antes de exportar, bloqueo real de licencias `non_commercial`/`gated`/`default_enabled: false`): ver [`docs/contrato_comun.md`](docs/contrato_comun.md).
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
| `mg_density` | mg | P2 | implemented | mg_density_model |
| `mg_mass_calc` | mg | P2 | implemented | mg_mass_calc_model |
| `mg_prior_comparison` | mg | P2 | implemented | mg_mass_calc_model, mg_density_model |
| `rx_tubes_lines` | rx | P2 | stub | tube_line_position |
| `rx_fracture` | rx | P2 | stub | fracture_detection_rx |
| `rx_bone_age` | rx | P2 | stub | rsna_bone_age |
| `rx_cobb` | rx | P2 | stub | cobb_angle_rx |
| `rx_leg_length` | rx | P2 | stub | leg_length_rx |
| `rx_knee_kl` | rx | P2 | stub | knee_kl_rx |
| `rx_ped_acetabular` | rx | P2 | stub | ped_acetabular_rx |
| `common_prior_comparison` | common | P2 | implemented | — |
| `common_license_audit` | common | P2 | implemented | — |
| `eco_technical_qa` | eco | P3 | stub | — |
| `eco_thyroid_tirads` | eco | P3 | stub | thyroid_tirads_model |
| `eco_echo_ef` | eco | P3 | stub | echonet_dynamic |

### Mamografía (MG)

- `mg_density`: densidad BI-RADS a/b/c/d con [nyukat/breast_density_classifier](https://github.com/nyukat/breast_density_classifier) (BSD-2-Clause, pesos incluidos en el repo). Requiere las 4 vistas (L-CC, R-CC, L-MLO, R-MLO), identificadas por `ImageLaterality`/`Laterality` + `ViewPosition`.
- `mg_mass_calc`: probabilidad benigno/maligno por vista y regiones sospechosas a partir de los mapas de saliencia de [nyukat/GMIC](https://github.com/nyukat/GMIC) (AGPL-3.0, copyleft). **GMIC no distingue masas de calcificaciones.** [Mammo-CLIP](https://github.com/batmanlab/Mammo-CLIP) sí lo hace, pero es CC BY-NC-SA 4.0 (no comercial): está catalogado y bloqueado por defecto (habilitar solo con `allow_non_commercial=True` o `MEDIMG_ALLOW_NON_COMMERCIAL=1`, mismo contrato que `common_license_audit`).
- `mg_prior_comparison`: compara hallazgos actual vs previo (nuevo/estable/crecido/reducido/resuelto) y cambio de densidad. `prior_path` (estudio o JSON de resultados) por opción o en el sidecar `<estudio>.order.json`. Sin registro de imagen: emparejamiento por posición normalizada.
- **Validación estricta del estudio:** todas las imágenes deben ser `Modality=MG` con un único `PatientID` y `StudyInstanceUID` (carpetas mezcladas se rechazan). Solo `ViewPosition` exactamente `CC`/`MLO` con lateralidad inequívoca; ML/LM, XCC*, vistas duplicadas o lateralidad en conflicto se rechazan salvo selección explícita (`view_overrides={ruta_relativa_o_SOPInstanceUID: "L-MLO" | None}`, ver `mg_common.describe_study` en local) o `ignore_nonstandard=True`.
- **Pseudónimos y export (contrato común, `docs/contrato_comun.md`):** MG usa directamente `qa/contract.py`; `src/medimg_kaggle/pseudonym.py` es solo una capa fina que delega en él y añade `key_id`. Los JSON y el `manifest.json` de Kaggle no guardan rutas, PatientID ni UIDs, sino IDs HMAC-SHA256 con los prefijos de common: `pt-…` (paciente), `st-…` (estudio), `se-…` (serie), `file-…` (ruta relativa). Clave: `MEDIMG_PSEUDO_KEY` (si falta, clave efímera por proceso); cada resultado lleva `pseudonymization: {"method": "hmac-sha256", "key": "env" | "ephemeral", "key_id": …}` (huella corta y no reversible de la clave) e `identity: {"patient_pseudo_id": …, "study_pseudo_id": …}`. La comparación con previa usa `contract.check_same_subject` (rechaza paciente distinto, mismo estudio, UIDs en claro y la falta de cualquiera de los dos ids en cualquier lado; devuelve `identity.status = "verified"`) y añade dos rechazos propios de MG: `key_id` distinto entre actual y previa, y partes masa/calcificación y densidad de un mismo lado que no coinciden. Los esquemas de `mg_density`, `mg_mass_calc`, `mg_prior_comparison` y de los adaptadores `mg_density_model`/`mg_mass_calc_model` están declarados en `qa/export.py` (allowlist); los errores del runner se exportan con `contract.error_fields` (tipo + mensaje saneado, sin traceback).
- Pesos: `torch.load(weights_only=True)` obligatorio; con torch < 1.13 se aborta en vez de deserializar el pickle.
- Los repos NYU no están en PyPI: clónelos y pase `repo_dir=` o `MEDIMG_NYU_DENSITY_REPO` / `MEDIMG_GMIC_REPO`; o `auto_clone=True` / `MEDIMG_MG_AUTO_CLONE=1` (nunca se descarga nada por defecto). Preprocesamiento DICOM aproximado al de los autores; no validado clínicamente.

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

# Contrato común de los módulos de QA

Todo módulo de `models/modules.yaml` (cualquier modalidad: tc, rm, rx, mg, eco, common) sigue estas reglas. El código de referencia está en `src/medimg_kaggle/qa/contract.py` (identidad y pseudonimización) y `src/medimg_kaggle/qa/license_audit.py` (licencias). Las pruebas que fijan el contrato están en `tests/test_common.py`.

> Herramienta de apoyo para investigación y QA. **No es un dispositivo médico**: todo resultado requiere la revisión de un radiólogo. Nunca se usan datos reales de pacientes en el repositorio ni en las pruebas.

## 1. Identidad (pseudonimizada)

Un estudio que se compara con otro lleva un bloque `identity` que solo contiene identificadores **pseudonimizados**:

```json
{"identity": {"patient_pseudo_id": "pt-3f9a…", "study_pseudo_id": "st-81c2…"}}
```

`contract.check_same_subject(actual, previo)` aplica estas reglas; `common_prior_comparison` lo llama siempre:

| Situación | Resultado |
|---|---|
| `patient_pseudo_id` distinto entre actual y previo | **rechazo**: `IdentityError` |
| mismo `study_pseudo_id` en ambos (el "previo" es el mismo estudio) | **rechazo**: `IdentityError` |
| un identificador con forma de UID DICOM en claro (`1.2.840…`) | **rechazo**: `IdentityError` (no está pseudonimizado) |
| falta `patient_pseudo_id` en alguno de los dos | se compara, pero `identity.status = "unverified"` y se añade un aviso a `issues` |
| mismo `patient_pseudo_id` y estudios distintos | `identity.status = "verified"` |

El bloque `identity` que devuelve `common_technical_qa` se puede pasar directamente a `common_prior_comparison`.

## 2. Pseudonimización antes de exportar

Ningún módulo exporta en claro StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID, PatientID ni rutas de archivo: los resultados (JSON, manifest) llevan `contract.pseudonymize(valor, prefijo)`.

- Formato `<prefijo>-<HMAC-SHA256 truncado>`. Prefijos: `pt` (paciente), `st` (estudio), `se` (serie) y `file` (ruta relativa al estudio).
- Clave: la variable de entorno `MEDIMG_PSEUDO_KEY`. Con ella, los seudónimos son estables entre ejecuciones (necesario para enlazar estudio actual y previo). Sin ella se usa una clave efímera por proceso: los seudónimos son coherentes dentro de una ejecución pero no se pueden enlazar entre ejecuciones. El resultado indica el modo en `pseudonymization.key` (`env` o `ephemeral`).
- La clave es un secreto: **nunca** se guarda en el repositorio.
- Los textos de `issues` no citan identificadores.

## 3. Licencias de pesos (bloqueo real)

Cada entrada de `models/catalog/*.yaml` documenta su licencia:

- `license_flags`: `none` | `custom` | `non_commercial` | `gated`.
- `license_source` (texto o lista) y/o `license_sources` (lista): URL del LICENSE o de la model card de donde se leyeron los términos. Ambos campos se combinan.
- `license_verified: "AAAA-MM-DD"`: fecha de la verificación. **Una URL sola no cuenta como verificación**: `verified` solo es verdadero si hay URL y una fecha válida que no esté en el futuro.
- `default_enabled: false` (opcional, en cualquier entrada, incluidas las `custom`): el modelo queda deshabilitado hasta que se habilite explícitamente.

`license_audit.ensure_model_allowed()` / `ensure_module_allowed()` **bloquean** (lanzan `LicenseError`) por defecto:

| Caso | Cómo habilitarlo explícitamente |
|---|---|
| `non_commercial` | `allow_non_commercial=True` · `MEDIMG_ALLOW_NON_COMMERCIAL=1` · `generate-job --allow-non-commercial` |
| `gated` | aceptar antes los términos upstream, y luego `allow_gated=True` · `MEDIMG_ALLOW_GATED=1` · `generate-job --allow-gated` |
| `default_enabled: false` | `enable_models=["id"]` · `MEDIMG_ENABLE_MODELS=id1,id2` · `generate-job --enable-model id` |

`default_enabled: true` nunca levanta un bloqueo `non_commercial` o `gated`.

Dónde se aplica el bloqueo (no basta con reportarlo):

- `modules.run_module()` revisa todos los modelos del módulo antes de ejecutarlo. Las opciones `allow_*` y `enable_models` las consume el bloqueo y no se pasan al módulo.
- `kaggle/runner_template.py` revisa el módulo o modelo **antes** de instalar dependencias. Si lo rechaza, escribe un `manifest.json` con `status: "blocked_by_license"` y sale con código **4**.

`common_license_audit` reporta el estado de todo el catálogo: modelos verificados y no verificados, restringidos, `default_enabled: false`, afirmaciones permisivas sin evidencia, y los módulos que quedan bloqueados.

## 4. Qué debe hacer un módulo nuevo

1. Declarar sus modelos en `models/modules.yaml`. El bloqueo de licencias se aplica solo, vía `run_module`.
2. Para cada modelo nuevo del catálogo, registrar `license_source(s)` y `license_verified`, y marcar `non_commercial`/`gated`/`default_enabled: false` cuando corresponda.
3. Si exporta datos derivados de DICOM: pseudonimizar con `contract.pseudonymize` y devolver un bloque `identity`.
4. Si compara estudios: usar `contract.check_same_subject` (o `prior_comparison.compare`).
5. Pruebas solo con datos sintéticos y mocks: sin pesos reales ni red.

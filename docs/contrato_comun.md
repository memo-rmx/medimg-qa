# Contrato común de los módulos de QA

Todo módulo de `models/modules.yaml` (cualquier modalidad: tc, rm, rx, mg, eco, common) sigue estas reglas. El código de referencia está en `src/medimg_kaggle/qa/contract.py` (identidad y pseudonimización) y `src/medimg_kaggle/qa/license_audit.py` (licencias). Las pruebas que fijan el contrato están en `tests/test_common.py`.

> Herramienta de apoyo para investigación y QA. **No es un dispositivo médico**: todo resultado requiere la revisión de un radiólogo. Nunca se usan datos reales de pacientes en el repositorio ni en las pruebas.

## 1. Identidad (pseudonimizada)

Un estudio que se compara con otro lleva un bloque `identity` que solo contiene identificadores **pseudonimizados**:

```json
{"identity": {"patient_pseudo_id": "pt-3f9a…", "study_pseudo_id": "st-81c2…"}}
```

`contract.check_same_subject(actual, previo)` aplica estas reglas; `common_prior_comparison` lo llama siempre. Solo se compara lo que se puede **probar**: ambos lados deben traer `patient_pseudo_id` (igual) y `study_pseudo_id` (distinto). Cualquier otro caso se rechaza:

| Situación | Resultado |
|---|---|
| `patient_pseudo_id` distinto entre actual y previo | **rechazo**: `IdentityError` |
| mismo `study_pseudo_id` en ambos (el "previo" es el mismo estudio) | **rechazo**: `IdentityError` |
| un identificador con forma de UID DICOM en claro (`1.2.840…`) | **rechazo**: `IdentityError` (no está pseudonimizado) |
| falta `patient_pseudo_id` en el actual o en el previo | **rechazo**: `IdentityError` (no se puede comprobar que sea el mismo paciente) |
| falta `study_pseudo_id` en el actual o en el previo | **rechazo**: `IdentityError` (no se puede comprobar que sean estudios distintos) |
| mismo `patient_pseudo_id` y `study_pseudo_id` distintos, ambos presentes | se compara con `identity.status = "verified"` (único estado posible) |

El bloque `identity` que devuelve `common_technical_qa` se puede pasar directamente a `common_prior_comparison`.

## 2. Pseudonimización antes de exportar

Ningún módulo exporta en claro StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID, PatientID ni rutas de archivo: los resultados (JSON, manifest) llevan `contract.pseudonymize(valor, prefijo)`.

- Formato `<prefijo>-<HMAC-SHA256 truncado>`. Prefijos: `pt` (paciente), `st` (estudio), `se` (serie), `file` (ruta relativa al estudio o al dataset) y `fd` (id de hallazgo).
- Clave: la variable de entorno `MEDIMG_PSEUDO_KEY`. Con ella, los seudónimos son estables entre ejecuciones (necesario para enlazar estudio actual y previo). Sin ella se usa una clave efímera por proceso: los seudónimos son coherentes dentro de una ejecución pero no se pueden enlazar entre ejecuciones. El resultado indica el modo en `pseudonymization.key` (`env` o `ephemeral`).
- La clave es un secreto: **nunca** se guarda en el repositorio.
- Los textos de `issues` no citan identificadores.

### Manifest del runner de Kaggle (allowlist)

`kaggle/runner_template.py` aplica lo mismo al `manifest.json`:

- **Casos.** Cada caso se identifica con `contract.case_pseudo_id(ruta relativa al dataset)` (`file-<HMAC>`). Ese valor va en `runs[].input` y es también el nombre de la carpeta de salida del caso. `runs[].output_dir` es ese mismo nombre, relativo a `/kaggle/working/outputs`. Nunca se exportan la ruta original, el nombre de la carpeta ni el del archivo.
- **Resultados = allowlist.** El resultado de cada módulo (`metadata`) y la `metadata` de cada adaptador pasan por `export.export_structured(valor, export.schema_for(module_id=… | model_id=…), output_dir=carpeta_del_caso, replacements=…)` (`src/medimg_kaggle/qa/export.py`). Solo sobreviven los campos declarados en `export.MODULE_SCHEMAS` / `export.ADAPTER_SCHEMAS`:
  - una clave no declarada se **elimina**; un valor que no pasa su validador se sustituye por `"<redacted>"`; ambos se cuentan en `runs[].redacted_fields` (un número, sin nombres de clave);
  - validadores: `NUM`, `BOOL`, `enum(...)`, `TOKEN` (texto corto `[A-Za-z0-9 _.+-]`, sin rutas ni UIDs), `PSEUDO` (`pt-|st-|se-|file-|fd-…`), `URL` (`http(s)://`), `DATE` (`AAAA-MM-DD`), `TEXT` (mensajes generados por el código, ≤ 500 caracteres), `OUT_PATH` y `Pattern(regex)` (coincidencia completa, sin UIDs y sin cambios tras el saneo genérico; p. ej. huellas de pesos sin rutas `<id>:sha256-<16hex>`); contenedores `Obj({...})`, `ListOf(...)`, `MapOf(...)` (claves de nombre que deben ser `TOKEN`) y `OneOf(...)` (el primer validador que acepte el valor sin redacciones);
  - **rutas**: solo `OUT_PATH`, y solo si apuntan dentro de la carpeta de salida del caso; se exportan **relativas a ella** (`runs[].output_path` también). Cualquier otra ruta (del input, de otro caso, `/mnt/…`) queda `"<redacted>"`;
  - todo string que sobrevive pasa además por el saneo genérico (`contract.scrub_text`: rutas absolutas → `<path>`, UIDs → `<uid>`, nombres/rutas del input → `<input>`);
  - un módulo o adaptador sin esquema declarado no exporta nada (`export.EMPTY_SCHEMA`). **Un módulo nuevo debe añadir su esquema** en `MODULE_SCHEMAS`.
- **Errores.** `contract.error_fields(exc, contract.input_replacements(input, dataset))` devuelve `{"status": "error", "error_type": "Tipo", "error": "Tipo: mensaje saneado"}`; **no** se exporta el traceback. El mensaje pasa por `contract.scrub_text`: ruta del input (absoluta o relativa), sus componentes y stems (`<input>`), el directorio del dataset (`<dataset>`), cualquier otra ruta absoluta (`<path>`) y cualquier token con forma de UID (`<uid>`).
- **Hallazgos de `common_prior_comparison`.** Los `id` de hallazgo vienen del input y se exportan solo como `contract.pseudonymize(id, "fd")`.

## 3. Licencias de pesos (solo registro informativo)

> **Decisión del responsable (2026-11-04): ninguna licencia bloquea la ejecución.** Todos los modelos del catálogo quedan habilitados por defecto, sin `MEDIMG_ENABLE_MODELS`, `MEDIMG_ALLOW_NON_COMMERCIAL` ni `MEDIMG_ALLOW_GATED`. La responsabilidad de respetar los términos de cada modelo (p. ej. uso no comercial) es de quien ejecuta los trabajos.

Cada entrada de `models/catalog/*.yaml` sigue documentando su licencia, como registro:

- `license_flags`: `none` | `custom` | `non_commercial` | `gated`.
- `license_source` (texto o lista) y/o `license_sources` (lista): URL del LICENSE o de la model card de donde se leyeron los términos. Ambos campos se combinan.
- `license_verified: "AAAA-MM-DD"`: fecha de la verificación. **Una URL sola no cuenta como verificación**: `verified` solo es verdadero si hay URL y una fecha válida que no esté en el futuro.
- `research_only: true` (opcional): pesos solo para investigación. `common_license_audit` lo reporta con el aviso **"no apto para uso clínico"** (`research_only`, `clinical_use_warning`).
- `default_enabled` (opcional): se registra, pero ya **no deshabilita** el modelo.

`license_audit.ensure_model_allowed()` / `ensure_module_allowed()` se conservan por compatibilidad y **nunca lanzan**: devuelven la clasificación con `license_notices` (p. ej. `non_commercial`, `gated`, `research_only`) y escriben un aviso en el log. Las opciones `allow_non_commercial`, `allow_gated`, `enable_models`, sus variables de entorno y los flags `generate-job --allow-non-commercial/--allow-gated/--enable-model` se aceptan y no tienen efecto.

- `modules.run_module()` descarta esas opciones y nunca bloquea. `license_gate: upfront|on_use` en `models/modules.yaml` solo indica dónde se registran los avisos (`modules.license_gate_mode`).
- `kaggle/runner_template.py` ya no rechaza trabajos ni casos por licencia (desaparecen `status: "blocked_by_license"` y el código de salida 4); el `manifest.json` lleva `license_notices` (avisos del catálogo por modelo, informativo).
- `common_license_audit` reporta el estado de todo el catálogo: verificados y no verificados, restringidos, `research_only`, afirmaciones permisivas sin evidencia y, por módulo, `restricted_models` (modelos con avisos). `blocked_models` siempre está vacío y `enabled_by_default` siempre es verdadero.

## 4. Qué debe hacer un módulo nuevo

1. Declarar sus modelos en `models/modules.yaml`. Los avisos de licencia se registran solos, vía `run_module` (no bloquean).
   Registrar su implementación en su propio archivo `src/medimg_kaggle/qa/registry_<modalidad>.py` (`IMPLEMENTATIONS = {"id": LazyImpl("medimg_kaggle.qa.<módulo>", "<función>")}`), **nunca** en `modules.py`: `modules.py` descubre esos archivos solo y es idéntico en todas las ramas, así que combinar ramas de modalidad no pierde código (`tests/test_module_registry.py`).
2. Para cada modelo nuevo del catálogo, registrar `license_source(s)` y `license_verified`, y marcar `non_commercial`/`gated`/`research_only` cuando corresponda (informativo).
3. Si exporta datos derivados de DICOM: pseudonimizar con `contract.pseudonymize` y devolver un bloque `identity`.
4. Declarar el esquema de su resultado en `export.MODULE_SCHEMAS` (si no, el manifest no exporta nada de él).
5. Si compara estudios: usar `contract.check_same_subject` (o `prior_comparison.compare`).
6. Pruebas solo con datos sintéticos y mocks: sin pesos reales ni red.

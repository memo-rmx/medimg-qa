# AGENTS.md — medimg-qa

## Propósito
Sistema de QA radiológico y segunda opinión de apoyo al radiólogo (RX, RM, TC, MG, ECO). Mapea modelos upstream (PyTorch: TotalSegmentator, TorchXRayVision, nnU-Net, SynthSeg, etc.) y corre trabajos por lotes en GPU de Kaggle. No es un dispositivo diagnóstico.

## Estructura
- `models/catalog/*.yaml`: catálogo de modelos y pesos por modalidad.
- `models/modules.yaml`: módulos de QA (26; varios pendientes).
- `src/`: runner de Kaggle, CLI `medimg-kaggle`, servidor MCP y módulos.
- `src/medimg_qa/dictation/`: dictado radiológico en español (ElevenLabs Scribe → borrador JSON).
- `kaggle/`: notebooks y kernels. `tests/`: pruebas. `tasks/`, `TASKS.md`: tareas por modalidad. `REVIEW.md`: revisiones.

## Cómo correr los tests
```
pip install -e .[dev]
pytest -q
```

## Reglas
- Nunca datos de pacientes ni PHI. Solo datos sintéticos o públicos (anonimizados de origen).
- Nunca secretos, tokens, `kaggle.json` ni cookies en el repo.
- Documentación en español.
- PRs pequeños; una tarea por rama; no tocar ramas de otros agentes (`claude/*`, Codex, Jules).
- Correr los tests antes de abrir un PR.
- Se une solo si pasa CI + revisión cruzada de otro agente + el sí de Jose.

## Estado actual (2026-11-03)
- Implementados: tc_organ_volumes, rx_chest, common_technical_qa, common_report_qa.
- PRs abiertos: #1–#6 (Claude, por modalidad), #7 smoke test Kaggle (Claude), #8 CI GitHub Actions (Jules).

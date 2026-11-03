# Tarea Claude Code: módulos tc

Repo: medimg-qa. Lee README.md, models/modules.yaml, models/catalog/ y REVIEW.md primero.

Objetivo: implementar los módulos stub de TC (CT): nódulos pulmonares + seguimiento de tamaño, hallazgos críticos (hemorragia intracraneal, neumotórax, TEP), score de calcio coronario, densidad ósea oportunista.

Reglas:
- Sigue la interfaz Adapter existente y el registro de módulos; cambia status a implemented solo si hay código real y pruebas.
- Usa los modelos/pesos upstream (PyTorch) listados en el catálogo; no descargues pesos en las pruebas: usa mocks y datos sintéticos.
- Verifica la licencia de pesos de cada modelo en su model card y actualiza el catálogo con la fuente (URL). Si es no comercial o con acceso restringido, márcalo y no lo hagas por defecto.
- Nunca uses datos reales de pacientes.
- Todas las pruebas deben pasar (`python -m pytest -q`).
- Toca solo archivos de tu modalidad más lo mínimo compartido, para evitar conflictos con otras sesiones paralelas.
- Abre un pull request contra master con un resumen en español.

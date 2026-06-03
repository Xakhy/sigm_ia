# SIGM-IA — Sistema de Gestión Municipal con Machine Learning
### Municipalidad Provincial de Yau

---

## Descripción
Sistema automatizado de gestión de trámites municipales que utiliza un modelo
Random Forest para clasificar la prioridad de cada trámite en tiempo real y
notificar a los ciudadanos mediante SMS y WhatsApp simulados.

---

## Instalación y ejecución

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Entrenar el modelo (genera model/ con los archivos .pkl)
python train_model.py

# 3. Levantar el servidor
python app.py

# 4. Abrir en el navegador
http://localhost:5000
```

---

## Componentes del sistema

| Archivo | Descripción |
|---|---|
| `train_model.py` | Genera datos históricos sintéticos y entrena el clasificador Random Forest |
| `app.py` | Backend Flask + API REST + frontend integrado |
| `model/` | Modelos y encoders serializados (joblib) |
| `sigm_ia.db` | Base de datos SQLite (se crea automáticamente) |

---

## API REST

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/tramites` | Lista todos los trámites ordenados por prioridad ML |
| POST | `/api/tramites` | Registra trámite → clasifica prioridad con ML → genera alertas |
| POST | `/api/tramites/<id>/avanzar` | Avanza el estado del trámite + envía alerta |
| GET | `/api/alertas` | Lista las últimas alertas SMS/WhatsApp enviadas |
| GET | `/api/stats` | Estadísticas generales del sistema |

---

## Modelo ML

- **Algoritmo:** Random Forest (100 estimadores, max_depth=8)
- **Features:** tipo de trámite, área, docs presentados/requeridos, días espera,
  historial del ciudadano, condición de vulnerabilidad, carga del área
- **Target:** CRITICO / ALTO / NORMAL / BAJO
- **F1-Score (weighted):** 0.75
- **Dataset de entrenamiento:** 2,000 registros sintéticos basados en reglas
  del negocio municipal peruano

---

## Sistema de Alertas

Cada cambio de estado genera automáticamente notificaciones simuladas por:
- SMS
- WhatsApp

Eventos que disparan alertas:
1. Trámite registrado
2. Documentación incompleta detectada
3. Cambio a EN_REVISION
4. Cambio a EN_PROCESO
5. Trámite RESUELTO

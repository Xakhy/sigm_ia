"""
SIGM-IA: Sistema Integrado de Gestión Municipal con IA
Backend Flask — API REST + gestión de trámites + alertas
"""
from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import sqlite3
import json
from datetime import datetime, timedelta
import random
import os

app = Flask(__name__)
DB = "sigm_ia.db"

# ── Cargar modelo ─────────────────────────────────────────────────────────────
clf    = joblib.load("model/rf_prioridad.pkl")
le_tipo = joblib.load("model/le_tipo.pkl")
le_area = joblib.load("model/le_area.pkl")
le_prio = joblib.load("model/le_prio.pkl")
TIPOS  = joblib.load("model/tipos.pkl")
AREAS  = joblib.load("model/areas.pkl")

# ── Base de datos ─────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tramites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ciudadano TEXT NOT NULL,
            dni TEXT NOT NULL,
            telefono TEXT NOT NULL,
            tipo_tramite TEXT NOT NULL,
            area TEXT NOT NULL,
            docs_requeridos INTEGER,
            docs_presentados INTEGER,
            dias_espera INTEGER DEFAULT 0,
            tramites_previos INTEGER DEFAULT 0,
            rechazos_previos INTEGER DEFAULT 0,
            es_vulnerable INTEGER DEFAULT 0,
            carga_area INTEGER DEFAULT 50,
            prioridad TEXT,
            prioridad_conf REAL,
            estado TEXT DEFAULT 'INGRESADO',
            fecha_ingreso TEXT,
            fecha_actualizacion TEXT,
            notas TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS alertas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tramite_id INTEGER,
            canal TEXT,
            mensaje TEXT,
            fecha TEXT,
            enviado INTEGER DEFAULT 1
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── Helpers ───────────────────────────────────────────────────────────────────
PRIORIDAD_COLOR = {
    "CRITICO": "#dc2626",
    "ALTO":    "#ea580c",
    "NORMAL":  "#2563eb",
    "BAJO":    "#16a34a",
}
ESTADO_SIGUIENTE = {
    "INGRESADO":   "EN_REVISION",
    "EN_REVISION": "EN_PROCESO",
    "EN_PROCESO":  "RESUELTO",
    "RESUELTO":    "RESUELTO",
}
DOCS_POR_TIPO = {t: random.randint(2, 6) for t in TIPOS}
DOCS_POR_TIPO["Licencia de Construccion"] = 6
DOCS_POR_TIPO["Licencia de Funcionamiento"] = 5
DOCS_POR_TIPO["Tramite SISFOH"] = 4

def predecir_prioridad(tramite_data):
    tipo_enc = le_tipo.transform([tramite_data["tipo_tramite"]])[0]
    area_enc = le_area.transform([tramite_data["area"]])[0]
    feats = np.array([[
        tipo_enc,
        area_enc,
        tramite_data["docs_requeridos"],
        tramite_data["docs_presentados"],
        tramite_data["dias_espera"],
        tramite_data["tramites_previos"],
        tramite_data["rechazos_previos"],
        tramite_data["es_vulnerable"],
        tramite_data["carga_area"],
    ]])
    pred = clf.predict(feats)[0]
    proba = clf.predict_proba(feats)[0]
    prioridad = le_prio.inverse_transform([pred])[0]
    confianza = float(proba.max())
    return prioridad, confianza

def registrar_alerta(conn, tramite_id, telefono, estado, prioridad):
    mensajes = {
        "INGRESADO":   f"Su tramite N°{tramite_id} fue registrado con prioridad {prioridad}. Le notificaremos cada avance.",
        "EN_REVISION": f"Su tramite N°{tramite_id} esta siendo revisado por el area responsable.",
        "EN_PROCESO":  f"Su tramite N°{tramite_id} esta en proceso de resolucion. Pronto tendra respuesta.",
        "RESUELTO":    f"Su tramite N°{tramite_id} fue RESUELTO. Puede recoger su documento en horario de oficina.",
    }
    msg = mensajes.get(estado, f"Su tramite N°{tramite_id} cambio de estado a: {estado}")
    ahora = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO alertas (tramite_id, canal, mensaje, fecha) VALUES (?, ?, ?, ?)",
        (tramite_id, "SMS", f"[SMS → {telefono}] {msg}", ahora)
    )
    conn.execute(
        "INSERT INTO alertas (tramite_id, canal, mensaje, fecha) VALUES (?, ?, ?, ?)",
        (tramite_id, "WhatsApp", f"[WhatsApp → {telefono}] {msg}", ahora)
    )

# ── Rutas API ─────────────────────────────────────────────────────────────────
@app.route("/api/tipos")
def api_tipos():
    return jsonify({"tipos": TIPOS, "areas": AREAS})

@app.route("/api/tramites", methods=["GET"])
def listar_tramites():
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM tramites ORDER BY CASE prioridad "
        "WHEN 'CRITICO' THEN 1 WHEN 'ALTO' THEN 2 WHEN 'NORMAL' THEN 3 ELSE 4 END, fecha_ingreso DESC"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/tramites", methods=["POST"])
def crear_tramite():
    data = request.json
    tipo = data["tipo_tramite"]
    area_idx = TIPOS.index(tipo) % len(AREAS)
    area = data.get("area", AREAS[area_idx])
    docs_req = DOCS_POR_TIPO.get(tipo, 3)
    docs_pres = int(data.get("docs_presentados", docs_req))
    es_vuln = 1 if data.get("es_vulnerable") else 0

    tramite_data = {
        "tipo_tramite": tipo,
        "area": area,
        "docs_requeridos": docs_req,
        "docs_presentados": docs_pres,
        "dias_espera": 0,
        "tramites_previos": int(data.get("tramites_previos", 0)),
        "rechazos_previos": int(data.get("rechazos_previos", 0)),
        "es_vulnerable": es_vuln,
        "carga_area": random.randint(30, 80),
    }
    prioridad, conf = predecir_prioridad(tramite_data)

    ahora = datetime.now().isoformat(timespec="seconds")
    conn = get_db()
    cur = conn.execute("""
        INSERT INTO tramites
        (ciudadano, dni, telefono, tipo_tramite, area, docs_requeridos, docs_presentados,
         tramites_previos, rechazos_previos, es_vulnerable, carga_area,
         prioridad, prioridad_conf, estado, fecha_ingreso, fecha_actualizacion)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        data["ciudadano"], data["dni"], data["telefono"], tipo, area,
        docs_req, docs_pres,
        tramite_data["tramites_previos"], tramite_data["rechazos_previos"],
        es_vuln, tramite_data["carga_area"],
        prioridad, conf, "INGRESADO", ahora, ahora
    ))
    tramite_id = cur.lastrowid
    registrar_alerta(conn, tramite_id, data["telefono"], "INGRESADO", prioridad)
    conn.commit()

    alerta_doc = ""
    if docs_pres < docs_req:
        faltantes = docs_req - docs_pres
        alerta_doc = f"ATENCION: Faltan {faltantes} documento(s). El ciudadano fue notificado."
        conn.execute(
            "INSERT INTO alertas (tramite_id, canal, mensaje, fecha) VALUES (?, ?, ?, ?)",
            (tramite_id, "SMS",
             f"[SMS → {data['telefono']}] Faltan {faltantes} doc(s) para completar su tramite N°{tramite_id}. Plazo: 5 dias.",
             ahora)
        )
        conn.commit()

    conn.close()
    return jsonify({
        "id": tramite_id,
        "prioridad": prioridad,
        "confianza": round(conf * 100, 1),
        "area": area,
        "docs_requeridos": docs_req,
        "alerta_doc": alerta_doc,
        "color": PRIORIDAD_COLOR[prioridad],
    }), 201

@app.route("/api/tramites/<int:tid>/avanzar", methods=["POST"])
def avanzar_tramite(tid):
    conn = get_db()
    row = conn.execute("SELECT * FROM tramites WHERE id=?", (tid,)).fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "No encontrado"}), 404
    nuevo_estado = ESTADO_SIGUIENTE.get(row["estado"], row["estado"])
    ahora = datetime.now().isoformat(timespec="seconds")
    conn.execute("UPDATE tramites SET estado=?, fecha_actualizacion=? WHERE id=?",
                 (nuevo_estado, ahora, tid))
    registrar_alerta(conn, tid, row["telefono"], nuevo_estado, row["prioridad"])
    conn.commit()
    conn.close()
    return jsonify({"id": tid, "nuevo_estado": nuevo_estado})

@app.route("/api/alertas")
def listar_alertas():
    tid = request.args.get("tramite_id")
    conn = get_db()
    if tid:
        rows = conn.execute("SELECT * FROM alertas WHERE tramite_id=? ORDER BY id DESC", (tid,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM alertas ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/stats")
def stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM tramites").fetchone()[0]
    criticos = conn.execute("SELECT COUNT(*) FROM tramites WHERE prioridad='CRITICO'").fetchone()[0]
    resueltos = conn.execute("SELECT COUNT(*) FROM tramites WHERE estado='RESUELTO'").fetchone()[0]
    alertas = conn.execute("SELECT COUNT(*) FROM alertas").fetchone()[0]
    por_prio = {}
    for row in conn.execute("SELECT prioridad, COUNT(*) as cnt FROM tramites GROUP BY prioridad").fetchall():
        por_prio[row["prioridad"]] = row["cnt"]
    conn.close()
    return jsonify({
        "total": total, "criticos": criticos,
        "resueltos": resueltos, "alertas_enviadas": alertas,
        "por_prioridad": por_prio
    })

# ── Frontend ──────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SIGM-IA · Sistema de Gestión Municipal</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#0a0e1a;--surface:#111827;--surface2:#1a2235;--border:#1e2d45;
  --blue:#3b82f6;--blue2:#1d4ed8;--red:#ef4444;--orange:#f97316;
  --green:#22c55e;--gray:#94a3b8;--text:#e2e8f0;--text2:#64748b;
  --critico:#ef4444;--alto:#f97316;--normal:#3b82f6;--bajo:#22c55e;
  --font:'Space Grotesk',sans-serif;--mono:'JetBrains Mono',monospace;
}
body{background:var(--bg);color:var(--text);font-family:var(--font);min-height:100vh}

/* Header */
.header{background:var(--surface);border-bottom:1px solid var(--border);padding:0 2rem;display:flex;align-items:center;gap:1rem;height:60px;position:sticky;top:0;z-index:100}
.logo{font-size:1.2rem;font-weight:700;color:var(--blue);letter-spacing:-0.5px}
.logo span{color:var(--text2);font-weight:400}
.header-badge{margin-left:auto;background:rgba(59,130,246,.15);border:1px solid rgba(59,130,246,.3);color:var(--blue);padding:.2rem .6rem;border-radius:4px;font-size:.75rem;font-family:var(--mono)}

/* Layout */
.container{display:grid;grid-template-columns:380px 1fr;gap:0;height:calc(100vh - 60px)}
.sidebar{background:var(--surface);border-right:1px solid var(--border);overflow-y:auto;padding:1.5rem}
.main{overflow-y:auto;padding:1.5rem;display:flex;flex-direction:column;gap:1.5rem}

/* Stats */
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem}
.stat{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:1rem;text-align:center}
.stat-num{font-size:1.8rem;font-weight:700;font-family:var(--mono);line-height:1}
.stat-label{font-size:.7rem;color:var(--text2);text-transform:uppercase;letter-spacing:.05em;margin-top:.3rem}

/* Form */
.form-title{font-size:.85rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--blue);margin-bottom:1rem}
.field{margin-bottom:.85rem}
.field label{display:block;font-size:.75rem;color:var(--text2);margin-bottom:.35rem;text-transform:uppercase;letter-spacing:.05em}
.field input,.field select{width:100%;background:var(--surface2);border:1px solid var(--border);color:var(--text);padding:.55rem .75rem;border-radius:6px;font-size:.85rem;font-family:var(--font);outline:none;transition:border .15s}
.field input:focus,.field select:focus{border-color:var(--blue)}
.field select option{background:var(--surface2)}
.field-row{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.checkbox-row{display:flex;align-items:center;gap:.5rem;margin-bottom:.85rem}
.checkbox-row input{width:auto}
.checkbox-row label{font-size:.8rem;color:var(--text)}

.btn{width:100%;padding:.7rem;border:none;border-radius:6px;font-family:var(--font);font-weight:600;font-size:.9rem;cursor:pointer;transition:all .15s}
.btn-primary{background:var(--blue);color:#fff}
.btn-primary:hover{background:var(--blue2)}
.btn-primary:disabled{opacity:.4;cursor:not-allowed}

/* Resultado ML */
.ml-result{background:var(--surface2);border-radius:8px;padding:1rem;margin-top:1rem;display:none}
.ml-result.show{display:block}
.ml-badge{display:inline-flex;align-items:center;gap:.4rem;padding:.4rem .8rem;border-radius:4px;font-family:var(--mono);font-weight:600;font-size:1rem}
.ml-conf{font-size:.75rem;color:var(--text2);margin-top:.4rem}
.ml-warning{background:rgba(249,115,22,.1);border:1px solid rgba(249,115,22,.3);color:#fdba74;padding:.6rem .8rem;border-radius:6px;font-size:.8rem;margin-top:.6rem}

/* Tramites table */
.section-title{font-size:.8rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--text2);display:flex;align-items:center;gap:.5rem}
.section-title::after{content:'';flex:1;height:1px;background:var(--border)}
.tramites-list{display:flex;flex-direction:column;gap:.5rem}
.tramite-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:.9rem 1rem;display:grid;grid-template-columns:auto 1fr auto auto;align-items:center;gap:.8rem;transition:border .15s}
.tramite-card:hover{border-color:var(--blue)}
.prio-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.tramite-info{}
.tramite-name{font-size:.85rem;font-weight:500}
.tramite-meta{font-size:.72rem;color:var(--text2);margin-top:.2rem;font-family:var(--mono)}
.estado-badge{font-size:.65rem;font-weight:600;padding:.2rem .5rem;border-radius:3px;text-transform:uppercase;letter-spacing:.05em;white-space:nowrap}
.estado-INGRESADO{background:rgba(148,163,184,.15);color:#94a3b8}
.estado-EN_REVISION{background:rgba(59,130,246,.15);color:#93c5fd}
.estado-EN_PROCESO{background:rgba(249,115,22,.15);color:#fdba74}
.estado-RESUELTO{background:rgba(34,197,94,.15);color:#86efac}
.btn-avanzar{background:transparent;border:1px solid var(--border);color:var(--text2);padding:.3rem .6rem;border-radius:4px;font-size:.72rem;cursor:pointer;font-family:var(--font);white-space:nowrap}
.btn-avanzar:hover{border-color:var(--blue);color:var(--blue)}
.btn-avanzar:disabled{opacity:.3;cursor:default}

/* Alertas */
.alertas-list{display:flex;flex-direction:column;gap:.4rem;max-height:280px;overflow-y:auto}
.alerta-item{background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:.6rem .8rem;font-size:.75rem}
.alerta-canal{font-family:var(--mono);font-weight:600;font-size:.7rem}
.alerta-canal.SMS{color:#a78bfa}
.alerta-canal.WhatsApp{color:#4ade80}
.alerta-msg{color:var(--text2);margin-top:.2rem;line-height:1.4}
.alerta-time{color:var(--text2);font-size:.65rem;opacity:.6;margin-top:.2rem;font-family:var(--mono)}

/* Empty */
.empty{text-align:center;color:var(--text2);font-size:.85rem;padding:2rem;border:1px dashed var(--border);border-radius:8px}

/* Scrollbar */
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}
</style>
</head>
<body>
<div class="header">
  <div class="logo">SIGM<span>-</span>IA</div>
  <span style="color:var(--text2);font-size:.8rem">Sistema de Gestión Municipal · Municipalidad Provincial de Yau</span>
  <div class="header-badge">Random Forest v1.0 · F1=0.75</div>
</div>

<div class="container">
  <!-- SIDEBAR: Formulario -->
  <div class="sidebar">
    <div class="form-title">Registrar Nuevo Trámite</div>

    <div class="field">
      <label>Ciudadano</label>
      <input id="ciudadano" type="text" placeholder="Nombre completo">
    </div>
    <div class="field-row">
      <div class="field">
        <label>DNI</label>
        <input id="dni" type="text" placeholder="12345678" maxlength="8">
      </div>
      <div class="field">
        <label>Teléfono</label>
        <input id="telefono" type="text" placeholder="987654321">
      </div>
    </div>
    <div class="field">
      <label>Tipo de Trámite</label>
      <select id="tipo_tramite"></select>
    </div>
    <div class="field-row">
      <div class="field">
        <label>Trámites previos</label>
        <input id="tramites_previos" type="number" value="0" min="0">
      </div>
      <div class="field">
        <label>Rechazos previos</label>
        <input id="rechazos_previos" type="number" value="0" min="0">
      </div>
    </div>
    <div class="field">
      <label>Documentos presentados</label>
      <input id="docs_presentados" type="number" value="3" min="0" max="6">
    </div>
    <div class="checkbox-row">
      <input id="es_vulnerable" type="checkbox">
      <label for="es_vulnerable">Ciudadano en condición de vulnerabilidad (SISFOH)</label>
    </div>

    <button class="btn btn-primary" id="btn-registrar" onclick="registrarTramite()">
      Clasificar y Registrar con ML →
    </button>

    <!-- Resultado ML -->
    <div class="ml-result" id="ml-result">
      <div style="font-size:.72rem;color:var(--text2);margin-bottom:.5rem;text-transform:uppercase;letter-spacing:.06em">Resultado del Modelo ML</div>
      <span class="ml-badge" id="ml-badge"></span>
      <div class="ml-conf" id="ml-conf"></div>
      <div id="ml-area" style="font-size:.78rem;color:var(--text2);margin-top:.4rem"></div>
      <div class="ml-warning" id="ml-warning" style="display:none"></div>
    </div>
  </div>

  <!-- MAIN: Stats + Trámites + Alertas -->
  <div class="main">
    <!-- Stats -->
    <div class="stats" id="stats-row">
      <div class="stat"><div class="stat-num" id="s-total">0</div><div class="stat-label">Total trámites</div></div>
      <div class="stat"><div class="stat-num" style="color:var(--critico)" id="s-criticos">0</div><div class="stat-label">Críticos</div></div>
      <div class="stat"><div class="stat-num" style="color:var(--green)" id="s-resueltos">0</div><div class="stat-label">Resueltos</div></div>
      <div class="stat"><div class="stat-num" style="color:var(--blue)" id="s-alertas">0</div><div class="stat-label">Alertas enviadas</div></div>
    </div>

    <!-- Trámites -->
    <div>
      <div class="section-title">Bandeja de Trámites (ordenados por prioridad ML)</div>
      <div style="height:.75rem"></div>
      <div class="tramites-list" id="tramites-list">
        <div class="empty">No hay trámites registrados. Ingrese uno desde el formulario.</div>
      </div>
    </div>

    <!-- Alertas -->
    <div>
      <div class="section-title">Últimas Alertas Enviadas</div>
      <div style="height:.75rem"></div>
      <div class="alertas-list" id="alertas-list">
        <div class="empty">Las alertas SMS/WhatsApp aparecerán aquí.</div>
      </div>
    </div>
  </div>
</div>

<script>
const PRIO_COLOR = {CRITICO:'#ef4444',ALTO:'#f97316',NORMAL:'#3b82f6',BAJO:'#22c55e'};

async function loadTipos(){
  const r = await fetch('/api/tipos');
  const d = await r.json();
  const sel = document.getElementById('tipo_tramite');
  d.tipos.forEach(t => {
    const o = document.createElement('option');
    o.value = t; o.textContent = t; sel.appendChild(o);
  });
}

async function loadStats(){
  const r = await fetch('/api/stats');
  const d = await r.json();
  document.getElementById('s-total').textContent = d.total;
  document.getElementById('s-criticos').textContent = d.criticos;
  document.getElementById('s-resueltos').textContent = d.resueltos;
  document.getElementById('s-alertas').textContent = d.alertas_enviadas;
}

async function loadTramites(){
  const r = await fetch('/api/tramites');
  const tramites = await r.json();
  const el = document.getElementById('tramites-list');
  if(!tramites.length){
    el.innerHTML = '<div class="empty">No hay trámites registrados.</div>';
    return;
  }
  el.innerHTML = tramites.map(t => `
    <div class="tramite-card" id="card-${t.id}">
      <div class="prio-dot" style="background:${PRIO_COLOR[t.prioridad]||'#94a3b8'}"></div>
      <div class="tramite-info">
        <div class="tramite-name">${t.ciudadano} — ${t.tipo_tramite}</div>
        <div class="tramite-meta">N°${t.id} · DNI ${t.dni} · ${t.area} · Prioridad: <span style="color:${PRIO_COLOR[t.prioridad]};font-weight:600">${t.prioridad}</span> (${Math.round(t.prioridad_conf*100)}%)</div>
      </div>
      <span class="estado-badge estado-${t.estado}">${t.estado.replace('_',' ')}</span>
      <button class="btn-avanzar" onclick="avanzar(${t.id})" ${t.estado==='RESUELTO'?'disabled':''}>
        ${t.estado==='RESUELTO'?'✓ Listo':'Avanzar →'}
      </button>
    </div>
  `).join('');
}

async function loadAlertas(){
  const r = await fetch('/api/alertas');
  const alertas = await r.json();
  const el = document.getElementById('alertas-list');
  if(!alertas.length){
    el.innerHTML = '<div class="empty">Sin alertas aún.</div>';
    return;
  }
  el.innerHTML = alertas.map(a => `
    <div class="alerta-item">
      <span class="alerta-canal ${a.canal}">${a.canal}</span>
      <div class="alerta-msg">${a.mensaje}</div>
      <div class="alerta-time">${a.fecha}</div>
    </div>
  `).join('');
}

async function registrarTramite(){
  const btn = document.getElementById('btn-registrar');
  btn.disabled = true; btn.textContent = 'Procesando ML...';
  const body = {
    ciudadano: document.getElementById('ciudadano').value || 'Ciudadano Anónimo',
    dni: document.getElementById('dni').value || '00000000',
    telefono: document.getElementById('telefono').value || '000000000',
    tipo_tramite: document.getElementById('tipo_tramite').value,
    docs_presentados: parseInt(document.getElementById('docs_presentados').value)||3,
    tramites_previos: parseInt(document.getElementById('tramites_previos').value)||0,
    rechazos_previos: parseInt(document.getElementById('rechazos_previos').value)||0,
    es_vulnerable: document.getElementById('es_vulnerable').checked,
  };
  const r = await fetch('/api/tramites',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d = await r.json();

  // Mostrar resultado ML
  const res = document.getElementById('ml-result');
  res.classList.add('show');
  const badge = document.getElementById('ml-badge');
  badge.textContent = `⬤  ${d.prioridad}`;
  badge.style.background = `${d.color}22`;
  badge.style.color = d.color;
  badge.style.border = `1px solid ${d.color}55`;
  document.getElementById('ml-conf').textContent = `Confianza del modelo: ${d.confianza}%  ·  Área asignada: ${d.area}  ·  Docs requeridos: ${d.docs_requeridos}`;
  const warn = document.getElementById('ml-warning');
  if(d.alerta_doc){warn.textContent=d.alerta_doc;warn.style.display='block';}
  else{warn.style.display='none';}

  await loadTramites();
  await loadAlertas();
  await loadStats();
  btn.disabled = false; btn.textContent = 'Clasificar y Registrar con ML →';
}

async function avanzar(id){
  await fetch(`/api/tramites/${id}/avanzar`,{method:'POST'});
  await loadTramites();
  await loadAlertas();
  await loadStats();
}

// Init
loadTipos();
loadTramites();
loadAlertas();
loadStats();
setInterval(()=>{loadStats();}, 10000);
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

if __name__ == "__main__":
    print("\n  SIGM-IA corriendo en → http://localhost:5000\n")
    app.run(debug=True, port=5000)

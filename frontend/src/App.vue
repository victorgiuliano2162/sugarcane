<template>
  <div class="app-wrapper">
    <!-- Navbar Superior -->
    <Navbar 
      :ws-connected="wsConnected" 
      :telemetry="telemetry" 
    />

    <main class="container">
      <!-- 1. Linha de Cards de Telemetria -->
      <section class="section-mb">
        <TelemetryCards :telemetry="telemetry" />
      </section>

      <!-- 2. Linha Central: Diagnóstico em Tempo Real + Mapa Cartográfico -->
      <section class="section-mb grid grid-cols-2">
        <LiveInferenceCard 
          :latest-diagnosis="latestDiagnosis" 
          :ws-connected="wsConnected"
          @send-image="handleSendImage"
        />
        <MapViewer :points="inspections" />
      </section>

      <!-- 3. Linha Inferior: Tabela Paginada de Inspeções e CSV -->
      <section class="section-mb">
        <InspectionsTable 
          :inspections="inspections" 
          @clear-history="handleClearHistory"
        />
      </section>

      <!-- 4. Configuração e Escaneamento de Redes Wi-Fi -->
      <section class="section-mb">
        <WifiConfigCard />
      </section>
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import Navbar from './components/Navbar.vue'
import TelemetryCards from './components/TelemetryCards.vue'
import LiveInferenceCard from './components/LiveInferenceCard.vue'
import MapViewer from './components/MapViewer.vue'
import InspectionsTable from './components/InspectionsTable.vue'
import WifiConfigCard from './components/WifiConfigCard.vue'

const wsConnected = ref(false)
let ws = null
let reconnectTimer = null

// Estado Reativo Global (valores neutros até chegada do 1º pacote telemetry)
const telemetry = ref({
  uptime_s: 0,
  chip_temp_c: null,
  cpu_freq_mhz: 240,
  sram_free_bytes: 0,
  psram_free_bytes: 0,
  wifi_mode: '--',
  rssi_dbm: 0,
  fps_throughput: 0,
  gps: {
    fix: false,
    satellites: 0,
    lat: 0,
    lon: 0,
    alt_m: 0
  }
})

const latestDiagnosis = ref({})
const inspections = ref([])

// Carrega o histórico real gravado na LittleFS da ESP32 (evitando dados mockados)
async function loadHistoryFromESP32() {
  try {
    const res = await fetch('/api/export-csv')
    if (!res.ok) return
    const text = await res.text()
    const lines = text.trim().split('\n')
    if (lines.length <= 1) {
      inspections.value = []
      return
    }

    const items = []
    // Cabeçalho: id,timestamp_epoch,lat,lon,alt_m,class_name,confidence,chip_temp_c,inference_ms,decode_ms
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i].trim()
      if (!line) continue
      const cols = line.split(',')
      if (cols.length >= 7) {
        const parseNum = (v) => {
          const n = parseFloat(v)
          return Number.isFinite(n) ? n : null
        }
        const infMs = parseNum(cols[8])
        const decMs = parseNum(cols[9])
        const parsedLat = parseNum(cols[2])
        const parsedLon = parseNum(cols[3])
        const parsedAlt = parseNum(cols[4])
        const parsedConf = parseNum(cols[6])
        items.push({
          id: Number.isFinite(parseInt(cols[0])) ? parseInt(cols[0]) : i,
          timestamp: Number.isFinite(parseInt(cols[1])) ? parseInt(cols[1]) : null,
          lat: parsedLat,
          lon: parsedLon,
          alt_m: parsedAlt,
          class_name: cols[5],
          confidence: parsedConf,
          anomaly_alert: !['Healthy', 'Healthy Leaves'].includes(cols[5]),
          timing: {
            decode_ms: decMs,
            inference_ms: infMs,
            total_chip_ms: (decMs !== null && infMs !== null) ? decMs + infMs : null
          }
        })
      }
    }

    inspections.value = items
    if (items.length > 0) {
      latestDiagnosis.value = items[items.length - 1]
    }
  } catch (err) {
    console.warn('Não foi possível carregar histórico inicial da ESP32:', err)
  }
}

// Envia foto real (binária JPEG) para o pipeline TFLite Micro na ESP32 via WebSocket
function handleSendImage(file) {
  if (!ws || !wsConnected.value) {
    alert('WebSocket desconectado. Aguarde conexão com a ESP32-S3.')
    return
  }
  const reader = new FileReader()
  reader.onload = (e) => {
    ws.send(e.target.result)
  }
  reader.readAsArrayBuffer(file)
}

// Gerenciador de WebSocket com Reconexão Automática
function setupWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  let host = window.location.host

  // Se estiver rodando em ambiente Vite Dev (porta 5173), tenta conectar ao ESP32 padrão
  if (host.includes('5173') || host.includes('localhost') || !host) {
    host = '192.168.4.1' // ou 'sugarcane.local'
  }

  const wsUrl = `${protocol}//${host}/ws`

  try {
    ws = new WebSocket(wsUrl)

    ws.onopen = () => {
      wsConnected.value = true
      console.log('[WS] Conectado ao ESP32-S3:', wsUrl)
      if (reconnectTimer) {
        clearInterval(reconnectTimer)
        reconnectTimer = null
      }
    }

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)

        if (data.type === 'telemetry') {
          telemetry.value = { ...telemetry.value, ...data }
        } else if (data.type === 'diagnosis' || data.classe || data.class_name) {
          const className = data.class_name ?? data.classe ?? '--'
          const gpsValid = Boolean(telemetry.value.gps?.fix)
          const rawLat = Number.isFinite(data.lat) ? data.lat : (gpsValid && Number.isFinite(telemetry.value.gps?.lat) ? telemetry.value.gps.lat : 0)
          const rawLon = Number.isFinite(data.lon) ? data.lon : (gpsValid && Number.isFinite(telemetry.value.gps?.lon) ? telemetry.value.gps.lon : 0)
          const rawAlt = Number.isFinite(data.alt_m) ? data.alt_m : (gpsValid && Number.isFinite(telemetry.value.gps?.alt_m) ? telemetry.value.gps.alt_m : 0)
          const rawDec = Number.isFinite(data.tempo_decode_ms) ? data.tempo_decode_ms : null
          const rawInf = Number.isFinite(data.tempo_ms) ? data.tempo_ms : null
          const rawConf = Number.isFinite(data.confidence) ? data.confidence : (Number.isFinite(data.confianca) ? data.confianca : null)
          const item = {
            id: data.id ?? (inspections.value.length + 1),
            timestamp: data.timestamp ?? Math.floor(Date.now() / 1000),
            class_name: className,
            confidence: rawConf,
            anomaly_alert: !['Healthy', 'Healthy Leaves'].includes(className),
            lat: rawLat,
            lon: rawLon,
            alt_m: rawAlt,
            timing: data.timing ?? {
              decode_ms: rawDec,
              inference_ms: rawInf,
              total_chip_ms: (rawDec !== null && rawInf !== null) ? rawDec + rawInf : null
            }
          }

          latestDiagnosis.value = item
          inspections.value.push(item)
        }
      } catch (err) {
        console.warn('[WS] Payload não JSON recebido:', event.data)
      }
    }

    ws.onclose = () => {
      wsConnected.value = false
      scheduleReconnect()
    }

    ws.onerror = () => {
      wsConnected.value = false
      ws.close()
    }
  } catch (err) {
    wsConnected.value = false
    scheduleReconnect()
  }
}

function scheduleReconnect() {
  if (!reconnectTimer) {
    reconnectTimer = setInterval(() => {
      console.log('[WS] Tentando reconectar ao ESP32...')
      setupWebSocket()
    }, 3000)
  }
}

function handleClearHistory() {
  if (ws && wsConnected.value) {
    ws.send(JSON.stringify({ cmd: 'clear_history', auth_token: 'sugarcane' }))
  }
  inspections.value = []
  latestDiagnosis.value = {}
}

onMounted(() => {
  loadHistoryFromESP32()
  setupWebSocket()
})

onUnmounted(() => {
  if (ws) ws.close()
  if (reconnectTimer) clearInterval(reconnectTimer)
})
</script>

<style scoped>
.app-wrapper {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.section-mb {
  margin-bottom: 1.25rem;
}
</style>

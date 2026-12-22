<template>
  <div class="card wifi-card">
    <div class="card-header wifi-header">
      <div class="wifi-title-group">
        <h2 class="card-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M5 12.55a11 11 0 0 1 14.08 0" />
            <path d="M1.42 9a16 16 0 0 1 21.16 0" />
            <path d="M8.53 16.11a6 6 0 0 1 6.95 0" />
            <line x1="12" y1="20" x2="12.01" y2="20" />
          </svg>
          Configuração de Rede Wi-Fi
        </h2>
        <span class="badge" :class="modeBadgeClass">
          {{ status.mode || 'SoftAP' }}
          <template v-if="status.ip && status.ip !== '0.0.0.0'"> · {{ status.ip }}</template>
        </span>
      </div>

      <div class="wifi-actions">
        <button class="btn btn-primary" :disabled="scanning || connecting" @click="scanNetworks">
          {{ scanning ? 'Escaneando...' : 'Escanear Redes' }}
        </button>
      </div>
    </div>

    <!-- Banner de status da conexão -->
    <div v-if="feedback.text" class="wifi-banner" :class="`banner-${feedback.type}`">
      <div>
        <strong>{{ feedback.title }}</strong>
        <p class="banner-msg">{{ feedback.text }}</p>
      </div>
      <div v-if="connectedUrl" class="banner-links">
        <a :href="connectedUrl" class="btn btn-primary btn-sm" target="_blank" rel="noopener">
          Abrir {{ status.ip }}
        </a>
        <a href="http://sugarcane.local" class="btn btn-ghost btn-sm" target="_blank" rel="noopener">
          sugarcane.local
        </a>
      </div>
    </div>

    <div class="wifi-body">
      <!-- Lista de redes encontradas -->
      <div class="wifi-list-col">
        <div class="sub-header">
          <span>Redes Próximas ({{ networks.length }})</span>
          <span v-if="status.sta_ssid" class="current-ssid">Salva: <code>{{ status.sta_ssid }}</code></span>
        </div>

        <div v-if="scanning" class="wifi-empty">
          Procurando redes Wi-Fi 2.4 GHz próximas...
        </div>

        <div v-else-if="networks.length === 0" class="wifi-empty">
          Clique em <strong>Escanear Redes</strong> para listar os pontos de acesso disponíveis ou informe o SSID manualmente ao lado.
        </div>

        <ul v-else class="network-list">
          <li
            v-for="net in networks"
            :key="net.ssid"
            class="network-item"
            :class="{ selected: form.ssid === net.ssid }"
            @click="selectNetwork(net)"
          >
            <div class="net-main">
              <span class="net-ssid">{{ net.ssid }}</span>
              <span v-if="status.mode !== 'SoftAP' && status.sta_ssid === net.ssid" class="badge badge-success badge-xs">
                Atual
              </span>
            </div>
            <div class="net-meta">
              <span class="net-auth">{{ net.open ? 'Aberta' : net.auth }}</span>
              <span class="net-ch">Ch {{ net.channel }}</span>
              <span class="net-rssi" :class="rssiClass(net.rssi)">{{ net.rssi }} dBm</span>
            </div>
          </li>
        </ul>
      </div>

      <!-- Formulário de conexão -->
      <form class="wifi-form-col" @submit.prevent="connectToWifi">
        <div class="sub-header">
          <span>Conectar à Rede</span>
        </div>

        <div class="form-group">
          <label for="wifi-ssid">Nome da Rede (SSID)</label>
          <input
            id="wifi-ssid"
            v-model.trim="form.ssid"
            type="text"
            maxlength="32"
            placeholder="Selecione na lista ou digite o SSID"
            required
          />
        </div>

        <div class="form-group">
          <label for="wifi-pass">
            Senha {{ selectedOpen ? '(Rede aberta — opcional)' : '' }}
          </label>
          <div class="pass-row">
            <input
              id="wifi-pass"
              v-model="form.password"
              :type="showPassword ? 'text' : 'password'"
              maxlength="64"
              :placeholder="selectedOpen ? 'Sem senha' : 'Digite a senha do Wi-Fi'"
              autocomplete="off"
            />
            <button type="button" class="btn btn-ghost btn-sm" @click="showPassword = !showPassword">
              {{ showPassword ? 'Ocultar' : 'Ver' }}
            </button>
          </div>
        </div>

        <button
          type="submit"
          class="btn btn-primary btn-full"
          :disabled="connecting || !form.ssid"
        >
          {{ connecting ? 'Conectando...' : 'Salvar e Conectar' }}
        </button>

        <p class="form-hint">
          As credenciais são salvas no NVS do ESP32-S3. Ao conectar em modo Station (STA), o novo IP aparecerá acima.
        </p>
      </form>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'

const scanning = ref(false)
const connecting = ref(false)
const showPassword = ref(false)
const selectedOpen = ref(false)
const networks = ref([])

const status = ref({
  mode: 'SoftAP',
  ip: '0.0.0.0',
  sta_ssid: '',
  rssi: 0,
  connect_state: 'idle',
  message: ''
})

const form = ref({
  ssid: '',
  password: ''
})

const feedback = ref({
  type: 'info',
  title: '',
  text: ''
})

let pollTimer = null
let pollAttempts = 0

const modeBadgeClass = computed(() => {
  if (status.value.mode === 'STA' || status.value.mode === 'AP+STA') return 'badge-success'
  if (status.value.mode === 'SoftAP') return 'badge-warning'
  return 'badge-neutral'
})

const connectedUrl = computed(() => {
  if (
    status.value.connect_state === 'connected' &&
    status.value.ip &&
    status.value.ip !== '0.0.0.0' &&
    status.value.ip !== '192.168.4.1'
  ) {
    return `http://${status.value.ip}`
  }
  return ''
})

function rssiClass(rssi) {
  if (rssi >= -60) return 'rssi-good'
  if (rssi >= -75) return 'rssi-mid'
  return 'rssi-weak'
}

function selectNetwork(net) {
  form.value.ssid = net.ssid
  selectedOpen.value = !!net.open
  if (net.open) {
    form.value.password = ''
  }
}

async function fetchStatus() {
  try {
    const res = await fetch('/api/wifi/status')
    if (!res.ok) return null
    const data = await res.json()
    status.value = { ...status.value, ...data }
    return data
  } catch {
    return null
  }
}

async function scanNetworks() {
  scanning.value = true
  feedback.value = { type: 'info', title: '', text: '' }
  try {
    const res = await fetch('/api/wifi/scan')
    const data = await res.json()
    if (data.status === 'ok') {
      networks.value = data.networks || []
      if (networks.value.length === 0) {
        feedback.value = {
          type: 'warning',
          title: 'Nenhuma rede encontrada',
          text: 'Verifique se há redes 2.4 GHz no alcance do ESP32-S3.'
        }
      }
    } else {
      feedback.value = {
        type: 'danger',
        title: 'Falha no escaneamento',
        text: data.message || 'Erro ao buscar redes Wi-Fi.'
      }
    }
  } catch (err) {
    feedback.value = {
      type: 'danger',
      title: 'Sem resposta do ESP32-S3',
      text: 'Não foi possível consultar /api/wifi/scan.'
    }
  } finally {
    scanning.value = false
  }
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

async function connectToWifi() {
  if (!form.value.ssid) return
  connecting.value = true
  stopPolling()
  feedback.value = {
    type: 'info',
    title: 'Conectando...',
    text: `Enviando credenciais para '${form.value.ssid}'...`
  }

  try {
    const res = await fetch('/api/wifi/connect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ssid: form.value.ssid,
        password: form.value.password
      })
    })
    const data = await res.json()
    if (data.status !== 'connecting') {
      connecting.value = false
      feedback.value = {
        type: 'danger',
        title: 'Não foi possível iniciar conexão',
        text: data.message || 'Tente novamente.'
      }
      return
    }

    pollAttempts = 0
    pollTimer = setInterval(async () => {
      pollAttempts++
      const st = await fetchStatus()
      if (!st) {
        if (pollAttempts >= 8) {
          stopPolling()
          connecting.value = false
          feedback.value = {
            type: 'warning',
            title: 'Conexão em transição',
            text: 'O ESP32-S3 pode já ter migrado para a rede escolhida. Conecte-se à mesma rede e acesse http://sugarcane.local.'
          }
        }
        return
      }

      if (st.connect_state === 'connected') {
        stopPolling()
        connecting.value = false
        form.value.password = ''
        feedback.value = {
          type: 'success',
          title: 'Conectado com sucesso!',
          text: st.message || `Conectado em ${st.sta_ssid} (${st.ip}).`
        }
      } else if (st.connect_state === 'failed') {
        stopPolling()
        connecting.value = false
        feedback.value = {
          type: 'danger',
          title: 'Falha na conexão',
          text: st.message || 'Verifique a senha e tente novamente.'
        }
      } else if (pollAttempts >= 12) {
        stopPolling()
        connecting.value = false
        feedback.value = {
          type: 'warning',
          title: 'Tempo limite atingido',
          text: 'Verifique o status da rede ou tente novamente.'
        }
      }
    }, 1500)
  } catch {
    connecting.value = false
    feedback.value = {
      type: 'danger',
      title: 'Erro de comunicação',
      text: 'Não foi possível enviar as credenciais ao ESP32-S3.'
    }
  }
}

onMounted(() => {
  fetchStatus()
})

onUnmounted(() => {
  stopPolling()
})
</script>

<style scoped>
.wifi-header {
  flex-wrap: wrap;
  gap: 0.75rem;
}

.wifi-title-group {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.75rem;
}

.wifi-body {
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 1.25rem;
}

@media (max-width: 820px) {
  .wifi-body {
    grid-template-columns: 1fr;
  }
}

.sub-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
  margin-bottom: 0.65rem;
}

.current-ssid code {
  font-family: var(--font-mono);
  color: var(--text-main);
  text-transform: none;
}

.wifi-empty {
  padding: 1.25rem;
  border: 1px dashed var(--border-card);
  border-radius: 0.5rem;
  color: var(--text-muted);
  font-size: 0.875rem;
  text-align: center;
}

.network-list {
  list-style: none;
  max-height: 240px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
  padding-right: 0.2rem;
}

.network-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.65rem 0.85rem;
  border-radius: 0.5rem;
  background: rgba(15, 23, 42, 0.55);
  border: 1px solid var(--border-card);
  cursor: pointer;
  transition: border-color 0.15s ease, background 0.15s ease;
}

.network-item:hover {
  border-color: #3b527d;
  background: var(--bg-card-hover);
}

.network-item.selected {
  border-color: var(--primary);
  background: rgba(16, 185, 129, 0.1);
}

.net-main {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  min-width: 0;
}

.net-ssid {
  font-weight: 600;
  font-size: 0.9rem;
  color: var(--text-main);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.net-meta {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-size: 0.75rem;
  font-family: var(--font-mono);
  color: var(--text-muted);
  flex-shrink: 0;
}

.net-auth {
  padding: 0.1rem 0.4rem;
  border-radius: 0.25rem;
  background: rgba(148, 163, 184, 0.12);
}

.rssi-good { color: #34d399; }
.rssi-mid  { color: #fbbf24; }
.rssi-weak { color: #f87171; }

.wifi-form-col {
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
  padding: 1rem;
  border-radius: 0.6rem;
  background: rgba(15, 23, 42, 0.45);
  border: 1px solid var(--border-card);
}

.form-group {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}

.form-group label {
  font-size: 0.8rem;
  color: var(--text-muted);
  font-weight: 500;
}

.form-group input {
  width: 100%;
  padding: 0.55rem 0.75rem;
  border-radius: 0.45rem;
  border: 1px solid var(--border-card);
  background: var(--bg-main);
  color: var(--text-main);
  font-size: 0.875rem;
  outline: none;
}

.form-group input:focus {
  border-color: var(--primary);
}

.pass-row {
  display: flex;
  gap: 0.5rem;
}

.btn-primary {
  background: var(--primary);
  color: #052e16;
}

.btn-primary:hover:not(:disabled) {
  background: var(--primary-hover);
  color: #fff;
}

.btn-primary:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.btn-ghost {
  background: rgba(148, 163, 184, 0.12);
  color: var(--text-main);
  border: 1px solid var(--border-card);
}

.btn-sm {
  padding: 0.4rem 0.7rem;
  font-size: 0.78rem;
  text-decoration: none;
}

.btn-full {
  width: 100%;
}

.badge-xs {
  padding: 0.1rem 0.4rem;
  font-size: 0.65rem;
}

.form-hint {
  font-size: 0.75rem;
  color: var(--text-dim);
  line-height: 1.4;
}

.wifi-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.75rem;
  padding: 0.75rem 1rem;
  border-radius: 0.5rem;
  margin-bottom: 1rem;
  font-size: 0.85rem;
}

.banner-msg {
  margin-top: 0.15rem;
  color: var(--text-main);
  opacity: 0.9;
}

.banner-links {
  display: flex;
  gap: 0.5rem;
}

.banner-info    { background: rgba(59, 130, 246, 0.14); border: 1px solid rgba(59, 130, 246, 0.35); color: #93c5fd; }
.banner-success { background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.35); color: #6ee7b7; }
.banner-warning { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.35); color: #fcd34d; }
.banner-danger  { background: rgba(239, 68, 68, 0.14);  border: 1px solid rgba(239, 68, 68, 0.35);  color: #fca5a5; }
</style>

# Backend do Teleprompter

API FastAPI com WebSocket para sincronizar telas do operador e do apresentador e persistir as sessões, roteiros, matérias, páginas, formatações, preferências e ponto de rolagem.

## Requisitos

- Python 3.10+
- PostgreSQL 16+ (recomendado para uso compartilhado) ou SQLite local para desenvolvimento
- Docker Compose apenas para subir o PostgreSQL incluído

## Desenvolvimento com PostgreSQL

No diretório deste projeto:

```bash
cp .env.example .env
# Altere POSTGRES_PASSWORD e mantenha DATABASE_URL com a mesma senha.
docker compose up -d postgres
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

No Windows PowerShell, ative o ambiente com `.venv\Scripts\Activate.ps1`. Para rodar rapidamente sem PostgreSQL, não crie o arquivo `.env`: o backend usa `teleprompter.db` (SQLite) no diretório de execução.

O backend cria as tabelas ao iniciar. Configure `DATABASE_URL` para outro endereço PostgreSQL em produção; codifique caracteres especiais da senha conforme URL encoding. Proteja o arquivo `.env` e não reutilize as credenciais de desenvolvimento em produção.

O ASR é modular. `ASR_ENGINE=auto` usa o Nemotron 3.5 ASR 0.6B quando os pesos locais estão completos e cai para faster-whisper quando não estão. O fallback processa arquivos localmente com CTranslate2/CPU (`int8`) e baixa os pesos na primeira execução. Nenhuma chave de API é necessária. O endpoint de arquivos aceita MP3, MP4, MPEG, MPGA, M4A, WAV e WEBM de até 25 MB.

Para migrar o ASR ao Gemini, configure `GEMINI_API_KEY` e
`GEMINI_MODEL=gemini-3.5-transcribe-live` somente no ambiente seguro do backend
e selecione `ASR_ENGINE=gemini`. Sem a chave, o serviço mantém o fallback local
e não envia áudio ao Google. `GEMINI_TIMEOUT_SECONDS` controla o limite da sessão
Live; o padrão é 30 segundos.

O caminho preferido para streaming é o WebSocket `/ws/{session_id}/transcription?model=nemotron`: PCM mono 24 kHz em base64, janelas cache-aware de 80/320/560/1120 ms e tokens parciais reais via `TextIteratorStreamer`. O seletor `model=whisper` mantém o caminho em lotes. `GET /api/asr/status` mostra o estado de cada engine sem carregar pesos. O Nemotron requer `transformers>=5.13`, `torch` e os pesos locais (5,27 GiB) ou acesso ao Hugging Face; em Railway sem GPU, mantenha o fallback.

O alinhamento compara a fala ao roteiro e classifica continuidade, omissão, repetição, retomada, improviso e mudança de página/matéria, com confiança e estabilização. Eventos são persistidos e transmitidos como `alignment`. O VAD local mede pausas a partir do PCM e o servidor calcula PPM real (`ppm`), PPM de articulação (`articulationPpm`), duração e janelas temporais por trecho; as métricas são transmitidas como `speech_metrics` e anexadas aos eventos de fala. O acesso ao microfone requer HTTPS ou `localhost`.

O controle manual é soberano: com `operatorOverride` ativo, a fala não desloca página, matéria ou posição. A retomada automática só volta após confirmação explícita do operador (comando `resume_ai` ou `POST /api/sessions/{session_id}/resume-ai`).

## API e WebSocket

- Saúde e conexão ao banco: `GET http://localhost:8000/api/health`
- Documentação interativa: `http://localhost:8000/docs`
- Estado persistido: `GET /api/sessions/{session_id}/state`
- Atualizar estado: `POST /api/sessions/{session_id}/state`, corpo `{"state": {...}}`
- Importar espelho: `POST /api/sessions/{session_id}/rundown`, corpo `{"stories": [...]}`. Valida o roteiro, preserva a ordem e os campos editoriais, persiste matérias/páginas e transmite a atualização aos clientes conectados.
- Transcrever áudio: `POST /api/transcriptions`, formulário multipart com os campos `audio` e `model` (`whisper` ou `nemotron`); retorna `{"text": "...", "model": "..."}`.
- Estado do ASR: `GET /api/asr/status`
- Eventos recentes: `GET /api/sessions/{session_id}/events?limit=50` (cada evento inclui `metrics` com PPM, pausa e timestamps)
- Histórico paginado para auditoria: `GET /api/sessions/{session_id}/history?limit=1000&offset=0`
- Métricas de fala e última sugestão da IA: `GET /api/sessions/{session_id}/speech`
- Confirmação segura da retomada automática: `POST /api/sessions/{session_id}/resume-ai`, corpo opcional `{"baseRevision": N}`
- WebSocket: `ws://localhost:8000/ws/{session_id}`
- Transcrição ao vivo: `ws://localhost:8000/ws/{session_id}/transcription`. Recebe `input_audio_buffer.append` com blocos PCM16 mono em base64 e `input_audio_buffer.commit` para transcrever o trecho localmente.

Na conexão WebSocket o cliente recebe `welcome` com o último estado persistido. Mensagens `sync` salvam e distribuem o estado. Comandos executáveis:

```json
{"type":"command","command":"pause"}
{"type":"command","command":"resume"}
{"type":"command","command":"next"}
{"type":"command","command":"previous"}
{"type":"command","command":"select_story","selectedStory":1}
{"type":"command","command":"select_page","pageIndex":0}
{"type":"command","command":"take_control"}
{"type":"command","command":"resume_ai"}
{"type":"speech_metrics","metrics":{"ppm":120,"articulationPpm":140,"pauseMs":800,"active":true}}
```

O formato dos roteiros e páginas pode ser visto em `../Residencia-Globo-Front/src/data/stories.json`. Campos adicionais das páginas, incluindo as marcações HTML sanitizadas pelo front, são preservados. Preferências da leitura (fonte, cores e contraste), tamanho do texto, velocidade, estado operacional e ponto relativo de rolagem também são salvos por sessão.

## Testes

```bash
python -m pytest
```

Os testes cobrem saúde do banco, importação e persistência do espelho, comandos WebSocket, dois clientes com edição ao vivo e reconexão, dedupe/conflict por revisão, serialização de status e alinhamento. O teste real do Nemotron é separado por exigir os pesos locais:

```bash
RUN_NEMOTRON_REAL_TEST=1 python -m pytest tests/test_nemotron_real_streaming.py
```

## Operação em computadores diferentes

1. Inicie o PostgreSQL e o backend no computador servidor com `--host 0.0.0.0`.
2. Permita a porta 8000 na rede confiável e configure no front `VITE_API_URL=http://IP-DO-SERVIDOR:8000`.
3. Se a origem do front não for localhost, inclua-a em `CORS_ORIGINS` no `.env` do backend e reinicie o servidor.
4. Execute o front com `npm run dev -- --host 0.0.0.0`.
5. Abra o front nos dois computadores usando o mesmo parâmetro de sessão, por exemplo `http://IP-DO-FRONT:5173/?session=estudio-a`.

Os clientes conectados ao mesmo processo do backend recebem comandos e atualizações em tempo real; o PostgreSQL preserva os dados após reinicializações. Para produção, use HTTPS/WSS, autenticação, credenciais seguras, backup e proxy reverso. A lista de conexões WebSocket é mantida no processo; execute uma única instância do backend enquanto não houver um broker pub/sub distribuído.

## Escopo do produto

O produto não requer conexão nem autenticação em sistemas editoriais externos. Roteiros são importados por JSON. O acompanhamento por voz pode ajustar o ponto de leitura, mas o operador continua com controle manual e pode assumir a qualquer momento.

## Deploy no Railway

O arquivo `railway.json` define o start command e o health check `/api/health`. Crie um projeto isolado, adicione PostgreSQL e configure `DATABASE_URL`, `CORS_ORIGINS` com as origens reais e `ASR_ENGINE=faster-whisper` enquanto os pesos do Nemotron não estiverem incluídos no ambiente. Não use os projetos `callmed` ou `pleasing-peace`.

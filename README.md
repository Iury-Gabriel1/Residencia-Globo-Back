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

O único provedor de reconhecimento de voz é o Gemini Live
(`gemini-4-live`). Configure `GEMINI_API_KEY` somente no ambiente
seguro do backend. Sem a chave, o endpoint de transcrição responde com erro
observável e as sessões de edição continuam funcionando. O endpoint de arquivos
aceita MP3, MP4, MPEG, MPGA, M4A, WAV e WEBM de até 25 MB; o áudio é decodificado
localmente com PyAV antes de ser enviado ao Gemini.

Se `GEMINI_MODEL` ainda estiver configurado como `gemini-3.5-transcribe-live`,
o backend migra automaticamente para `gemini-4-live`.

A transcrição ao vivo usa o WebSocket `/ws/{session_id}/transcription`: PCM mono
24 kHz em base64, buffer por trecho e uma conexão Live curta por commit. Cada
trecho é isolado: uma falha do Gemini não encerra o WebSocket nem a captura do
microfone. O envio usa blocos de 400 ms e aguarda até 0,45 s pela transcrição
final após a última resposta (ajustável por `GEMINI_FINAL_GRACE_SECONDS`).
`GEMINI_TIMEOUT_SECONDS` limita toda a operação de cada trecho, incluindo
conexão, envio de áudio e resposta (padrão 12 s), e
`GEMINI_MAX_ATTEMPTS` o número de tentativas. `GET /api/asr/status` mostra o
estado do Gemini sem expor segredos.

Na captura ao vivo, títulos, manchetes e palavras-chave do roteiro são enviados
como vocabulário contextual do Gemini (até 100 termos da região atual do
roteiro, atualizado a cada 5 s). Frases curtas com correspondência forte, como “A
prefeitura”, também podem avançar o ponto confirmado; o teleprompter destaca
as palavras reconhecidas até esse ponto. O alinhador também reconhece títulos
únicos de outras páginas para trocar de página imediatamente; títulos ambíguos
não provocam saltos.

O alinhamento compara a fala ao roteiro e classifica continuidade, omissão, repetição, retomada, improviso e mudança de página/matéria, com confiança e estabilização. Eventos são persistidos e transmitidos como `alignment`. O VAD local mede pausas a partir do PCM e o servidor calcula PPM real (`ppm`), PPM de articulação (`articulationPpm`), duração e janelas temporais por trecho; as métricas são transmitidas como `speech_metrics` e anexadas aos eventos de fala. O acesso ao microfone requer HTTPS ou `localhost`.

O controle manual é soberano: com `operatorOverride` ativo, a fala não desloca página, matéria ou posição. Quando a sessão está apenas pausada, a rolagem só começa sozinha após uma correspondência contextual estável, de alta confiança, com pelo menos 6 palavras do roteiro e próxima do ponto confirmado (`ALIGNMENT_AUTO_START_CONFIDENCE`, `ALIGNMENT_AUTO_START_WORDS` e `ALIGNMENT_AUTO_START_LOOKAHEAD_WORDS`). Ruído, fala curta e improvisos não iniciam a leitura. A retomada explícita continua disponível pelo comando `resume_ai` ou `POST /api/sessions/{session_id}/resume-ai`.

## API e WebSocket

- Saúde e conexão ao banco: `GET http://localhost:8000/api/health`
- Documentação interativa: `http://localhost:8000/docs`
- Estado persistido: `GET /api/sessions/{session_id}/state`
- Atualizar estado: `POST /api/sessions/{session_id}/state`, corpo `{"state": {...}}`
- Importar espelho: `POST /api/sessions/{session_id}/rundown`, corpo `{"stories": [...]}`. Valida o roteiro, preserva a ordem e os campos editoriais, persiste matérias/páginas e transmite a atualização aos clientes conectados.
- Transcrever áudio: `POST /api/transcriptions`, formulário multipart com o campo `audio` (o campo opcional `model` só aceita `gemini`); retorna `{"text": "...", "model": "..."}`.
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

Os testes cobrem saúde do banco, importação e persistência do espelho, comandos
WebSocket, dois clientes com edição ao vivo e reconexão, dedupe/conflict por
revisão, resolução Gemini-only, isolamento de falhas por trecho, gating do
auto-start e alinhamento. Testes com áudio real do Gemini exigem
`GEMINI_API_KEY`, rede e microfone humano; eles não rodam no CI.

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

O arquivo `railway.json` define o start command e o health check `/api/health`. Crie um projeto isolado, adicione PostgreSQL e configure `DATABASE_URL`, `CORS_ORIGINS` com as origens reais e `GEMINI_API_KEY` como segredo do ambiente. Não use os projetos `callmed` ou `pleasing-peace`.

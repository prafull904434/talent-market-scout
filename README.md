# talent market scout

talent market scout helps you understand the job market for a role and location

it searches job ads with the adzuna api, checks which ads are relevant, and creates a short report about demand, pay, skills, and hiring outlook

## what it does

- asks questions when a role or location is unclear
- gathers and checks job postings, then removes likely duplicates
- summarises demand, employer-stated pay, common skills, and hiring outlook
- shows the evidence and confidence behind its findings
- saves each report as markdown and json, with a record of the run
- offers a command-line tool and a streamlit web app

job ads show employer demand, not the number of available candidates, so the hiring outlook is not a full supply-and-demand measure

## what you need

- python 3.11 or newer
- an [adzuna api key](https://developer.adzuna.com/)
- a key for one language model provider, such as [google gemini](https://aistudio.google.com/apikey), anthropic, or openai

ollama can be used with a local model instead of a model api key

## install on windows

run these commands in the vs code powershell terminal from the project folder

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ui,dev]"
Copy-Item .env.example .env
code .env
```

in `.env`, add your adzuna details and one model key

```dotenv
ADZUNA_APP_ID=your-adzuna-app-id
ADZUNA_APP_KEY=your-adzuna-app-key
GEMINI_API_KEY=your-gemini-api-key
```

keep your real keys private and do not commit `.env`

## run it

run a market search from the terminal

```powershell
python -m talent_scout "Data Analyst, Bangalore"
```

the program may ask questions in the terminal if the request is unclear

start the web app

```powershell
python -m streamlit run app.py
```

run the offline test suite

```powershell
pytest
```

tests do not need api keys, but running a search does

generate sample reports using live api data

```powershell
python scripts/generate_samples.py
```

sample generation needs valid adzuna and model keys

## reports and saved data

reports are saved under `outputs/` as `brief.md`, `brief.json`, and `transcript.md`

sample reports are in [`samples/`](samples/)

## models

one provider key is enough, the project includes support for:

| provider | environment variable |
|---|---|
| anthropic | `ANTHROPIC_API_KEY` |
| openai | `OPENAI_API_KEY` |
| google gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| mistral | `MISTRAL_API_KEY` |
| groq | `GROQ_API_KEY` |
| deepseek | `DEEPSEEK_API_KEY` |
| xai | `XAI_API_KEY` |
| openrouter | `OPENROUTER_API_KEY` |
| ollama | no key required |

the anthropic, openai, and gemini integrations are installed by default

install an optional provider with its extra, for example:

```powershell
python -m pip install -e ".[groq]"
```

set `SCOUT_MODEL` in `.env` to choose a model, for example `SCOUT_MODEL=gemini`

## data and limits

- job data comes from the adzuna api, not web scraping
- salary statistics use employer-stated pay; adzuna salary estimates are excluded
- pay periods are converted to yearly figures and currencies may be converted using exchange rates
- adzuna often provides only a short part of each job description, so some skills may be missed
- duplicates, reposts, and adzuna's approximate search counts can affect results
- searches cover one market at a time
- the app uses local sqlite storage, which may not suit a shared production deployment

## project guides

- [architecture notes](docs/architecture.md) explain how the agent works
- [write-up](WRITEUP.md) covers design choices, limitations, and possible improvements
- [environment example](.env.example) lists available settings

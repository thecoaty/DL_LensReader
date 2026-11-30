
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from google import genai
from google.genai import types


# Configurações
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY não encontrada. Confira o arquivo .env"
    )

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-3.8-flash"

app = FastAPI(
    title="LensReader API",
    description="API para leitura de receitas oftalmológicas",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "status": "online",
        "projeto": "LensReader API",
        "modelo": MODEL_NAME
    }


@app.post("/receitas/analisar")
def analisar_receita(arquivo: UploadFile = File(...)):

    # Verifica o formato informado
    tipos_permitidos = {
        "image/jpeg": "JPEG",
        "image/png": "PNG",
        "image/webp": "WEBP"
    }

    if arquivo.content_type not in tipos_permitidos:
        raise HTTPException(
            status_code=400,
            detail="Formato não permitido. Envie JPG, PNG ou WEBP."
        )

    imagem_bytes = arquivo.file.read()

    if len(imagem_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="A imagem deve ter no máximo 10 MB."
        )

    # Valida se o arquivo realmente é uma imagem
    try:
        imagem = Image.open(BytesIO(imagem_bytes))
        imagem.verify()

        imagem = Image.open(BytesIO(imagem_bytes))
        formato_real = imagem.format

        if formato_real != tipos_permitidos[arquivo.content_type]:
            raise HTTPException(
                status_code=400,
                detail="O conteúdo da imagem não corresponde ao formato informado."
            )

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Não foi possível reconhecer a imagem."
        )

    prompt = """
    Você é um sistema especializado em transcrever receitas oftalmológicas.

    Analise cuidadosamente a imagem e extraia os dados da receita.

    REGRAS IMPORTANTES:
    - Não invente valores.
    - Preserve os sinais positivos e negativos.
    - Não confunda OD (olho direito) com OE (olho esquerdo).
    - Se um campo não estiver presente, retorne null.
    - Se um campo estiver ilegível, retorne null.
    - Não transforme valores ilegíveis em suposições.
    - O eixo deve ser representado em graus.
    - A adição deve ser identificada separadamente.
    - Não confunda DNP com altura.
    - Não inclua nome, CPF, telefone ou outros dados pessoais do paciente.
    - Se houver dúvida na leitura, indique o campo em campos_para_confirmar.

    Retorne somente um JSON válido, sem explicações ou Markdown.

    Utilize exatamente esta estrutura:

    {
        "tipo_receita": null,
        "olho_direito": {
            "esferico": null,
            "cilindrico": null,
            "eixo": null,
            "adicao": null,
            "dnp": null,
            "altura": null,
            "prisma": null,
            "base": null
        },
        "olho_esquerdo": {
            "esferico": null,
            "cilindrico": null,
            "eixo": null,
            "adicao": null,
            "dnp": null,
            "altura": null,
            "prisma": null,
            "base": null
        },
        "data_receita": null,
        "observacoes": [],
        "campos_para_confirmar": [],
        "confianca_leitura": "baixa"
    }

    Em tipo_receita, utilize "visao_simples", "multifocal" ou "nao_identificada"
    quando for possível identificar.

    Em confianca_leitura, utilize "baixa", "media" ou "alta".

    Os valores numéricos devem ser retornados como números, não como texto.
    Quando não houver informação, utilize null.
    """

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=imagem_bytes,
                    mime_type=arquivo.content_type
                )
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0
            )
        )

        resultado = json.loads(response.text)

        return {
            "sucesso": True,
            "arquivo": arquivo.filename,
            "dados_receita": resultado
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail="O modelo retornou uma resposta que não pôde ser interpretada como JSON."
        )

    except Exception as erro:
        tipo_erro = type(erro).__name__
        mensagem_erro = str(erro)

        print("\n========== ERRO GEMINI ==========")
        print(f"Tipo: {tipo_erro}")
        print(f"Mensagem: {mensagem_erro}")
        print("================================\n")

        raise HTTPException(
            status_code=502,
            detail=f"Erro Gemini: {tipo_erro}: {mensagem_erro}"
        )
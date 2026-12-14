import datetime
from io import BytesIO
import re
import unicodedata
import altair as alt
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import streamlit as st

st.set_page_config(page_title="Ranking de temas consultados frecuentemente", layout="wide")
st.title("Extracción de los temas consultados frecuentemente a buzon15@pucp.edu.pe - Facultad de Derecho PUCP")
st.caption("Natural Language Processing · Anonimización automática")

# --- EXPRESIONES REGULARES PRECOMPILADAS ---
RE_EMAIL = re.compile(r"\S+@\S+")
RE_COD_ETIQUETA = re.compile(
    r"(?i)\b(?:con\s+)?(?:c[oó]d(?:igo|\.)?|dni|carn[eé])\s*(?:es\s*)?[:#\-]?\s*[aA]?\d[\d\s\-]{4,12}\b"
)
RE_COD_PAREN = re.compile(r"\(\s*[aA]?\d{6,10}\s*\)")
RE_COD_PUCP = re.compile(r"\b(?:[aA]\d{6,10}|\d{7,10}|(?:19|20)\d{2}[\s\-]\d{4,6})\b")
RE_SALUDO_NOMBRE = re.compile(
    r"(?i)\b(estimad[oa]s?(?:\s+(?:srta?\.?|sra?\.?|dr\.?|dra\.?|mg\.?|prof\.?|se[nñ]orit[oa]|se[nñ]or(?:a)?))?|buen[oa]s\s+(?:d[ií]as|tardes|noches)|hola)\s*[,:]?\s+(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,3})(?=[,.:;\n]|$)"
)
RE_PRESENTACION = re.compile(
    r"(?i)\b(mi nombre es|me llamo|soy(?:\s+(?:el|la)\s+(?:alumn[oa]|estudiante))?|quien suscribe)\s*[,:]?\s+(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de\s+la|del|de|y|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)){0,4})"
)
RE_ETIQUETA_PERSONA = re.compile(
    r"(?i)\b(alumn[oa]|estudiante|nombre(?:\s+completo)?)\s*[:\-]\s*[^\n.,;]+"
)
RE_FIRMA = re.compile(
    r"(?i)\b(atentamente|atte\.?|saludos(?:\s+cordiales)?|cordialmente|muchas gracias)\s*[,:\n]+\s*(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de\s+la|del|de|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)){0,5})"
)
RE_BORDE_DER = re.compile(r"(\s*[-|/,]\s*)([^\-|/,\(\)]+)$")
RE_BORDE_IZQ = re.compile(r"^([^\-|/,\(\)]+)(\s*[-|/]\s*)")
RE_PAREN_TXT = re.compile(r"\(([^\(\)]+)\)")
RE_BLOQUE_TITULO = re.compile(
    r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de|del|la|las|los)\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,3}\b"
)
RE_BLOQUE_MAYUS = re.compile(r"\b[A-ZÁÉÍÓÚÑ]{3,}(?:\s+[A-ZÁÉÍÓÚÑ]{3,}){1,3}\b")
RE_SALUDO_INICIO = re.compile(
    r"(?i)^(estimad[oa]s?(?:\s+miembros\s+del\s+buz[oó]n\s*\d+)?|buen(?:os)?\s+d[ií]as|buenas\s+tardes|buenas\s+noches|hola)[^.\n]*[.,:\n]*"
)
RE_ESPERO_BIEN = re.compile(r"(?i)espero(?:ndo)?\s+(?:que\s+)?se\s+encuentren\s+bien[.,\s]*")
RE_RESPUESTA = re.compile(r"^(Re|Fwd|RV|RE|FWD)\s*:", re.IGNORECASE)
RE_PERIODO_FECHA = re.compile(r"^(\d{4})-0?(\d{1,2})-01(?:\s+00:00:00)?$")

RE_TOKEN_PALABRA = re.compile(r"\b[a-zA-Z0-9áéíóúÁÉÍÓÚñÑ]+\b")
RE_CODIGO_CURSO = re.compile(r"^[A-Za-z]{2,4}\d{3,4}$")
RE_INICIO_ORACION = re.compile(r"(^|[.!?]\s+|:\s+)([a-záéíóúñ])")

# Asuntos genéricos que nunca deben usarse como título del ranking
RE_ASUNTO_GENERICO = re.compile(
    r"^(?:muy\s+)?(?:urgente\s*[-:|/]?\s*)?(?:consulta|duda|sobre|problema|solicitud|informacion|urgencia)?\s*"
    r"(?:de\s+|sobre\s+|acerca\s+de\s+|en\s+)?(?:la\s+)?(?:matricula|consulta|urgente|academica|horario)?"
    r"(?:\s+202\d[\s.\-]*[12]?)?\.?$"
)

# Taxonomía estandarizada de ejes temáticos (evita duplicados en el ranking)
EJES_TEMATICOS = [
    ("Excepción de matrícula", re.compile(r"\bexcepcion(?:es|al)?\b")),
    (
        "Matrícula en otra unidad académica",
        re.compile(r"\botra(?:s)?\s+unidad(?:es)?\b|\b2\s+unidades\b|\bunidades\s+web\b"),
    ),
    ("Matrícula extemporánea", re.compile(r"\bextemporane[oa]\b")),
    ("Matrícula fuera de término", re.compile(r"\bfuera\s+de\s+termino\b")),
    (
        "Cierre de curso o reemplazo de horario cerrado",
        re.compile(r"\bcierre\s+de\s+curso\b|\bhorario\s+cerrado\b|\breemplaza\b"),
    ),
    (
        "Ampliación de vacantes y lista de espera",
        re.compile(
            r"\bvacante(?:s)?\b|\bampliacion\s+de\s+cupo\b|\blista\s+de\s+espera\b|\btopad[oa]s?\b|\bposicion\s+\d+/\d+\b"
        ),
    ),
    ("Retiro de curso o retiro extraordinario", re.compile(r"\bretiro\b|\bdesmatricular\b")),
    (
        "Constancia de egreso y trámite de grado o bachiller",
        re.compile(r"\begres[oa]\b|\bbachiller\b|\bdiploma\b|\bconstancia\s+de\s+egres"),
    ),
    (
        "Constancia o certificado de matrícula y notas",
        re.compile(r"\bconstancia\b|\bhistorial\b|\brecord\b|\bcertificado\b"),
    ),
    (
        "Cartas de presentación, orden de mérito y CRAEST",
        re.compile(
            r"\bcarta(?:s)?\b|\btercio\b|\bquinto\b|\bmedio\s+superior\b|\branking\b|\bcraest\b"
        ),
    ),
    (
        "Convalidación o exoneración de cursos y créditos",
        re.compile(r"\bconvalidacion\b|\bexonerar\b|\bexoneracion\b|\barticulacion\b"),
    ),
    (
        "Cambio de plan de estudios y malla curricular",
        re.compile(
            r"\bmalla\b|\bplan\s+201\d\b|\bplan\s+de\s+estudios\b|\breincorporacion\b|\breintegr"
        ),
    ),
    (
        "Ampliación o límite de créditos",
        re.compile(r"\bcreditos\b|\blimite\s+de\s+creditos\b|\bampliacion\s+de\s+creditos\b"),
    ),
    (
        "Restricción por condición de infractor o segunda matrícula",
        re.compile(
            r"\binfractor(?:a)?\b|\bsegunda\s+vez\b|\bsolo\s+me\s+dejan\s+llevar\b|\bsolo\s+podre\s+llevar\b"
        ),
    ),
    (
        "Apertura, cruce o cambio de horarios y turnos",
        re.compile(
            r"\bcruce\b|\bturno(?:s)?\b|\bapertura\s+de\s+(?:nuevo\s+)?horario\b|\babrir\s+un\s+horario\b|\baumento\s+de\s+horarios\b|\bcambio\s+de\s+horario\b|\bhorarios\s+disponibles\b"
        ),
    ),
    (
        "Cursos electivos, requisitos y preinscripción",
        re.compile(
            r"\belectivo(?:s)?\b|\bpreinscripcion\b|\brequisito(?:s)?\b|\bclinica\s+juridica\b|\bseminario\b"
        ),
    ),
    (
        "Matrícula en Programa de Segunda Especialidad (PSE)",
        re.compile(r"\bpse\b|\bsegunda\s+especialidad\b"),
    ),
    (
        "Matrícula 0 y matrícula preferente",
        re.compile(r"\bmatricula\s+0\b|\bdeportista\b|\bpreferente\b"),
    ),
    (
        "Pagos, cuotas pendientes y deuda financiera",
        re.compile(r"\bcuota(?:s)?\b|\bdeuda\b|\bpago(?:s)?\b|\bprorrateo\b|\btesoreria\b|\bboleta\b"),
    ),
    (
        "Error o visualización de matrícula en Campus / Intranet",
        re.compile(
            r"\bintranet\b|\bcampus\b|\berror\b|\bno\s+visualiz|\bno\s+veo\s+reflejad|\bno\s+fui\s+matriculad|\bno\s+se\s+me\s+permite\b|\bplataforma\s+no\s+me\b"
        ),
    ),
    (
        "Consulta sobre sumilla o recalificación",
        re.compile(r"\bsumilla\b|\brecalificacion\b"),
    ),
    ("Alquiler de casilleros", re.compile(r"\bcasillero(?:s)?\b")),
]

SIGLAS_CONSERVAR = {
    "PUCP", "CRAEST", "SUNEDU", "PSE", "DNI", "TIC", "PAIDEIA",
    "EEGGLL", "EEGGCC", "REA", "CV", "PDF", "FAQ",
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "X",
}
PROPIOS_GEOGRAFICOS = {"peru": "Perú", "perú": "Perú", "lima": "Lima"}

TERMINOS_ACADEMICOS = {
    "pucp", "craest", "sunedu", "beca", "prorrateo", "urgente", "muy",
    "matricula", "egreso", "retiro", "curso", "cursos", "pse", "derecho",
    "ingenieria", "intranet", "constancia", "solicitud", "horario", "horarios",
    "vacante", "vacantes", "ampliacion", "extraordinario", "extemporanea",
    "extemporaneo", "promedio", "ciclo", "creditos", "cuotas", "pendientes",
    "pago", "cruce", "problema", "problemas", "sobre", "consulta", "consultas",
    "apoyo", "inscripcion", "cambio", "ranking", "academico", "academica",
    "fuera", "termino", "proceso", "sistema", "romanico", "germanico",
    "registral", "constitucional", "maestria", "articulacion", "vertical",
    "excepcion", "excepciones", "autorizacion", "diploma", "bachiller",
    "tramite", "tramites", "respaldo", "correo", "facultad", "especialidad",
    "alumno", "alumna", "estudiante", "semestre", "periodo", "fecha", "fechas",
    "nota", "notas", "examen", "final", "parcial", "practica", "practicas",
    "juridica", "civil", "penal", "laboral", "administrativo", "internacional",
    "procesal", "tributario", "mercantil", "romano", "filosofia", "economia",
    "contabilidad", "historia", "sociologia", "lima", "peru", "san", "miguel",
    "campus", "biblioteca", "secretaria", "general", "direccion", "estudios",
    "generales", "letras", "ciencias", "educacion", "gestion", "comunicaciones",
    "arte", "diseno", "arquitectura", "psicologia", "ingles", "idioma", "idiomas",
    "certificado", "historial", "record", "boleta", "deuda", "financiera",
    "tesoreria", "bienestar", "salud", "seguro", "medico", "licencia", "reserva",
    "reincorporacion", "traslado", "interno", "externo", "convalidacion",
    "tesis", "seminario", "investigacion", "clinica", "consultorio",
    "pregrado", "posgrado", "doctorado", "diplomatura", "programa", "segunda",
    "cierre", "cerrado", "apertura", "abierto", "cupo", "cupos", "lista", "espera",
    "buenos", "dias", "buenas", "tardes", "noches", "estimado", "estimada",
    "estimados", "estimadas", "hola", "atentamente", "saludos", "cordiales",
    "gracias", "muchas", "favor", "por", "para", "con", "sin", "entre",
    "hasta", "desde", "hacia", "segun", "mediante", "durante", "ante", "bajo",
    "del", "las", "los", "una", "uno", "unos", "unas", "este", "esta", "estos",
    "estas", "ese", "esa", "esos", "esas", "aquel", "aquella", "que", "cual",
    "quien", "como", "cuando", "donde", "porque", "pero", "sino", "aunque",
    "mas", "menos", "tambien", "solo", "solamente", "aun", "todavia", "ya",
    "ayer", "hoy", "manana", "enero", "febrero", "marzo", "abril", "mayo",
    "junio", "julio", "agosto", "septiembre", "setiembre", "octubre", "noviembre",
    "diciembre", "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
}


@st.cache_resource
def cargar_modelo_nlp():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def formatear_estilo_aa(texto: str) -> str:
    if not texto:
        return ""
    t = str(texto).strip().lower()

    def _reemplazar_token(match):
        palabra = match.group(0)
        upper = palabra.upper()
        if upper in SIGLAS_CONSERVAR or RE_CODIGO_CURSO.match(palabra):
            return upper
        if palabra in PROPIOS_GEOGRAFICOS:
            return PROPIOS_GEOGRAFICOS[palabra]
        return palabra

    t = RE_TOKEN_PALABRA.sub(_reemplazar_token, t)
    t = RE_INICIO_ORACION.sub(lambda m: m.group(1) + m.group(2).upper(), t)
    return t


def normalizar_periodo(val) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, (pd.Timestamp, datetime.datetime, datetime.date)):
        return f"{val.year}-{val.month}"
    s = str(val).strip()
    m = RE_PERIODO_FECHA.match(s)
    return f"{m.group(1)}-{m.group(2)}" if m else s


def detectar_columna(df: pd.DataFrame, candidatos: list[str]) -> str | None:
    mapa = {c.strip().lower(): c for c in df.columns}
    for cand in candidatos:
        if cand in mapa:
            return mapa[cand]
    return None


def construir_regex_remitentes(serie_remitentes: pd.Series) -> re.Pattern | None:
    ignorar = TERMINOS_ACADEMICOS | {"edu", "pe", "gmail", "hotmail", "outlook", "yahoo"}
    mapa_vocales = {
        "a": "[aáàäâ]", "e": "[eéèëê]", "i": "[iíìïî]",
        "o": "[oóòöô]", "u": "[uúùüû]", "n": "[nñ]",
    }
    tokens = set()
    for val in serie_remitentes.dropna().unique():
        s = str(val)
        fuentes = re.sub(r"<[^>]+>", " ", s) + " " + " ".join(re.findall(r"([a-zA-Z0-9._-]+)@", s))
        for tok in re.sub(r"[\"'(),._\-0-9]", " ", fuentes).split():
            t_clean = quitar_tildes(tok).lower()
            if len(t_clean) >= 3 and t_clean not in ignorar:
                tokens.add("".join(mapa_vocales.get(c, re.escape(c)) for c in t_clean))

    if not tokens:
        return None
    return re.compile(rf"\b(?:{'|'.join(sorted(tokens, key=len, reverse=True))})\b", re.IGNORECASE)


def es_bloque_nombre(frase: str) -> bool:
    palabras = [
        quitar_tildes(re.sub(r"^[^a-zA-ZáéíóúÁÉÍÓÚñÑ]+|[^a-zA-ZáéíóúÁÉÍÓÚñÑ]+$", "", p)).lower()
        for p in frase.split()
    ]
    palabras = [p for p in palabras if p]
    sustantivas = [p for p in palabras if p not in {"de", "del", "la", "las", "los", "y"}]
    return (
        2 <= len(palabras) <= 5
        and len(sustantivas) >= 2
        and not any(p in TERMINOS_ACADEMICOS for p in sustantivas)
    )


def anonimizar_texto(texto: str, re_remitentes: re.Pattern | None) -> str:
    t = str(texto) if pd.notna(texto) else ""
    t = RE_EMAIL.sub(" ", t)
    t = RE_COD_ETIQUETA.sub(" ", t)
    t = RE_COD_PAREN.sub(" ", t)
    t = RE_COD_PUCP.sub(" ", t)
    if re_remitentes is not None:
        t = re_remitentes.sub(" ", t)
    t = RE_SALUDO_NOMBRE.sub(r"\1", t)
    t = RE_PRESENTACION.sub(" ", t)
    t = RE_ETIQUETA_PERSONA.sub(" ", t)
    t = RE_FIRMA.sub(r"\1", t)
    t = RE_BORDE_DER.sub(lambda m: "" if es_bloque_nombre(m.group(2)) else m.group(0), t)
    t = RE_BORDE_IZQ.sub(lambda m: "" if es_bloque_nombre(m.group(1)) else m.group(0), t)
    t = RE_PAREN_TXT.sub(lambda m: " " if es_bloque_nombre(m.group(1)) else m.group(0), t)
    t = RE_BLOQUE_TITULO.sub(lambda m: " " if es_bloque_nombre(m.group(0)) else m.group(0), t)
    t = RE_BLOQUE_MAYUS.sub(lambda m: " " if es_bloque_nombre(m.group(0)) else m.group(0), t)
    t = re.sub(r"\(\s*[-|:,;/]*\s*\)", " ", t)
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    t = re.sub(r"[-|:,;/]+\s*$|^\s*[-|:,;/]+\s*", "", t)
    return re.sub(r"\s+", " ", t).strip()


def limpiar_cuerpo(cuerpo_anon: str) -> str:
    cuerpo = RE_SALUDO_INICIO.sub(" ", cuerpo_anon)
    cuerpo = RE_ESPERO_BIEN.sub(" ", cuerpo)
    return re.sub(r"\s+", " ", cuerpo).strip()


def asignar_eje_tematico(asunto_anon: str, cuerpo_limpio: str) -> str | None:
    """Asigna un eje temático estandarizado analizando primero el asunto y luego el cuerpo."""
    txt_asunto = quitar_tildes(asunto_anon).lower()
    txt_cuerpo = quitar_tildes(cuerpo_limpio[:700]).lower()

    for eje, patron in EJES_TEMATICOS:
        if patron.search(txt_asunto):
            return eje
    for eje, patron in EJES_TEMATICOS:
        if patron.search(txt_cuerpo):
            return eje
    return None


def es_asunto_generico(asunto: str) -> bool:
    norm = re.sub(r"[^a-z0-9\s.\-:/]", " ", quitar_tildes(asunto).lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return not norm or bool(RE_ASUNTO_GENERICO.match(norm))


def extraer_titulo_desde_cuerpo(cuerpo_limpio: str) -> str:
    """Si el asunto era genérico ('Consulta matrícula'), extrae la idea central del cuerpo."""
    oraciones = [o.strip() for o in re.split(r"[.\n!?]", cuerpo_limpio) if len(o.strip()) > 15]
    if not oraciones:
        return "Consulta específica sobre situación académica"
    frase = oraciones[0]
    frase = re.sub(
        r"(?i)^(?:el motivo de (?:mi|este) correo es|me comunico (?:con ustedes )?para|les escribo para|quisiera saber|ten[ií]a una consulta (?:sobre|respecto a)?)\s*",
        "",
        frase,
    ).strip()
    return (frase[:78].rstrip() + "...") if len(frase) > 80 else frase


@st.cache_data(show_spinner=False)
def procesar_faqs(
    asuntos: tuple[str, ...],
    cuerpos: tuple[str, ...],
    remitentes: tuple[str, ...],
    n_preguntas: int = 20,
) -> pd.DataFrame:
    modelo = cargar_modelo_nlp()
    re_rem = construir_regex_remitentes(pd.Series(remitentes)) if remitentes else None

    registros = []
    for a_raw, c_raw in zip(asuntos, cuerpos):
        a_anon = anonimizar_texto(a_raw, re_rem)
        c_limpio = limpiar_cuerpo(anonimizar_texto(c_raw, re_rem))
        txt_nlp = re.sub(r"\s+", " ", f"{a_anon}. {c_limpio}").strip()
        if len(txt_nlp) <= 10:
            continue
        eje = asignar_eje_tematico(a_anon, c_limpio)
        registros.append({
            "Asunto_Anon": a_anon,
            "Cuerpo_Limpio": c_limpio,
            "texto_nlp": txt_nlp,
            "Eje": eje,
        })

    if not registros:
        return pd.DataFrame()

    df_val = pd.DataFrame(registros)
    total_validos = len(df_val)
    embeddings = modelo.encode(df_val["texto_nlp"].tolist(), show_progress_bar=False)

    resultados = []

    # 1. Consolidar correos clasificados en ejes temáticos estandarizados (cero duplicados)
    for eje, grupo in df_val[df_val["Eje"].notna()].groupby("Eje"):
        idxs = grupo.index.tolist()
        centro = embeddings[idxs].mean(axis=0, keepdims=True)
        idx_local, _ = pairwise_distances_argmin_min(centro, embeddings[idxs])
        fila_rep = df_val.loc[idxs[idx_local[0]]]

        variaciones = []
        vistos = set()
        for a in grupo["Asunto_Anon"]:
            if a.strip():
                a_aa = formatear_estilo_aa(a)
                if a_aa not in vistos:
                    vistos.add(a_aa)
                    variaciones.append(a_aa)
            if len(variaciones) == 5:
                break

        resultados.append({
            "N°": 0,
            "Pregunta / Tema Frecuente": eje,
            "Ejemplo de Consulta": formatear_estilo_aa(fila_rep["texto_nlp"]),
            "Cantidad de Correos": len(idxs),
            "% del Total": round((len(idxs) / total_validos) * 100, 1),
            "Otros Asuntos Agrupados": variaciones,
        })

    # 2. Sub-agrupar semánticamente los correos que no cayeron en ejes predefinidos
    df_otros = df_val[df_val["Eje"].isna()]
    if len(df_otros) > 0:
        idxs_otros = df_otros.index.tolist()
        emb_otros = embeddings[idxs_otros]
        k_otros = min(max(3, n_preguntas - len(resultados)), len(df_otros))
        kmeans = KMeans(n_clusters=k_otros, random_state=42, n_init="auto")
        sub_clusters = kmeans.fit_predict(emb_otros)
        indices_centro, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, emb_otros)

        titulos_usados = {r["Pregunta / Tema Frecuente"].lower() for r in resultados}

        for cid in pd.Series(sub_clusters).value_counts().index:
            miembros_local = [i for i, c in enumerate(sub_clusters) if c == cid]
            fila_rep = df_val.loc[idxs_otros[indices_centro[cid]]]

            # Priorizar un asunto específico del grupo; si todos son genéricos, extraer del cuerpo
            candidatos_asunto = [
                df_val.loc[idxs_otros[i], "Asunto_Anon"]
                for i in miembros_local
                if not es_asunto_generico(df_val.loc[idxs_otros[i], "Asunto_Anon"])
            ]
            if candidatos_asunto:
                titulo_crudo = candidatos_asunto[0]
            else:
                titulo_crudo = extraer_titulo_desde_cuerpo(fila_rep["Cuerpo_Limpio"])

            titulo_aa = formatear_estilo_aa(titulo_crudo)
            if titulo_aa.lower() in titulos_usados:
                continue
            titulos_usados.add(titulo_aa.lower())

            variaciones = []
            vistos = set()
            for i in miembros_local:
                a = df_val.loc[idxs_otros[i], "Asunto_Anon"]
                if a.strip():
                    a_aa = formatear_estilo_aa(a)
                    if a_aa not in vistos:
                        vistos.add(a_aa)
                        variaciones.append(a_aa)
                if len(variaciones) == 5:
                    break

            resultados.append({
                "N°": 0,
                "Pregunta / Tema Frecuente": titulo_aa,
                "Ejemplo de Consulta": formatear_estilo_aa(fila_rep["texto_nlp"]),
                "Cantidad de Correos": len(miembros_local),
                "% del Total": round((len(miembros_local) / total_validos) * 100, 1),
                "Otros Asuntos Agrupados": variaciones,
            })

    df_res = (
        pd.DataFrame(resultados)
        .sort_values(by="Cantidad de Correos", ascending=False)
        .head(n_preguntas)
        .reset_index(drop=True)
    )
    df_res["N°"] = df_res.index + 1
    df_res["Etiqueta_Grafico"] = [
        f"#{n} {t[:60]}" for n, t in zip(df_res["N°"], df_res["Pregunta / Tema Frecuente"])
    ]
    return df_res


# --- INTERFAZ STREAMLIT ---
archivo = st.file_uploader(
    "Sube tu matriz exportada de Google Sheets (.xlsx)",
    type=["xlsx"],
)

if archivo is not None:
    df_raw = pd.read_excel(archivo, sheet_name=0)
    col_asunto = detectar_columna(df_raw, ["asunto", "subject"]) or "Asunto"
    col_cuerpo = detectar_columna(df_raw, ["cuerpo", "body", "mensaje"]) or "Cuerpo"
    col_rem = detectar_columna(df_raw, ["remitente", "de", "from", "correo", "email"])
    col_per = detectar_columna(df_raw, ["periodo", "semestre", "ciclo"])

    with st.sidebar:
        st.header("Filtros de análisis")

        if col_per:
            df_raw["Periodo_Limpio"] = df_raw[col_per].map(normalizar_periodo)
            semestres = sorted(p for p in df_raw["Periodo_Limpio"].unique() if p)
            periodo_sel = st.selectbox("Semestre académico", ["Todos los semestres"] + semestres)
        else:
            df_raw["Periodo_Limpio"] = "Todos los semestres"
            periodo_sel = "Todos los semestres"

        solo_entrantes = st.checkbox("Excluir respuestas (Re: / Fwd:)", value=True)
        quitar_duplicados = st.checkbox("Eliminar duplicados del mismo remitente", value=True)
        top_n = st.slider("Cantidad de preguntas frecuentes", 5, 30, 20)

    df_filtrado = df_raw.copy()
    if periodo_sel != "Todos los semestres":
        df_filtrado = df_filtrado[df_filtrado["Periodo_Limpio"] == periodo_sel]

    if solo_entrantes:
        df_filtrado = df_filtrado[
            ~df_filtrado[col_asunto].fillna("").astype(str).str.match(RE_RESPUESTA)
        ]

    if quitar_duplicados and col_rem:
        df_filtrado["_asunto_dedup"] = (
            df_filtrado[col_asunto]
            .fillna("")
            .map(lambda x: RE_RESPUESTA.sub("", quitar_tildes(x).lower()).strip())
        )
        df_filtrado["_rem_dedup"] = (
            df_filtrado[col_rem].fillna("").map(lambda x: quitar_tildes(x).lower().strip())
        )
        df_filtrado = df_filtrado.drop_duplicates(subset=["_asunto_dedup", "_rem_dedup"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Correos en Excel", len(df_raw))
    col2.metric("Consultas filtradas", len(df_filtrado))
    col3.metric("Temas a extraer", min(top_n, len(df_filtrado)))

    if len(df_filtrado) > 0:
        with st.spinner("Estandarizando ejes temáticos y anonimizando consultas..."):
            df_faqs = procesar_faqs(
                tuple(df_filtrado[col_asunto].fillna("").astype(str)),
                tuple(df_filtrado[col_cuerpo].fillna("").astype(str)),
                tuple(df_filtrado[col_rem].fillna("").astype(str)) if col_rem else (),
                n_preguntas=top_n,
            )

        st.subheader(f"Top {len(df_faqs)} Preguntas Frecuentes — {periodo_sel}")

        grafico = (
            alt.Chart(df_faqs)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Cantidad de Correos:Q", title="Cantidad de consultas"),
                y=alt.Y(
                    "Etiqueta_Grafico:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelLimit=380),
                ),
                tooltip=[
                    alt.Tooltip("N°:Q", title="Puesto"),
                    alt.Tooltip("Pregunta / Tema Frecuente:N", title="Eje temático"),
                    alt.Tooltip("Cantidad de Correos:Q", title="Consultas"),
                    alt.Tooltip("% del Total:Q", title="% del total"),
                ],
            )
            .properties(height=max(420, len(df_faqs) * 28))
        )
        st.altair_chart(grafico, use_container_width=True)

        st.dataframe(
            df_faqs[["N°", "Pregunta / Tema Frecuente", "Cantidad de Correos", "% del Total"]],
            use_container_width=True,
            hide_index=True,
        )

        for _, row in df_faqs.iterrows():
            titulo = (
                f"#{row['N°']} | {row['Pregunta / Tema Frecuente']} "
                f"({row['Cantidad de Correos']} consultas — {row['% del Total']}%)"
            )
            with st.expander(titulo):
                st.write(f"**Texto representativo:** {row['Ejemplo de Consulta']}")
                st.write("**Asuntos reales agrupados en este eje:**")
                for asunto in row["Otros Asuntos Agrupados"]:
                    st.write(f"- {asunto}")

        buffer = BytesIO()
        df_export = df_faqs.drop(columns=["Otros Asuntos Agrupados", "Etiqueta_Grafico"])
        df_export.to_excel(buffer, index=False, engine="openpyxl")
        st.download_button(
            label=f"Descargar Top {len(df_faqs)} FAQ en Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"Top_FAQ_{periodo_sel.replace(' ', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.warning("No quedaron correos con los filtros seleccionados.")

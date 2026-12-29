"""Tabla adjunta al mensaje fijado de Minigolfo."""
import sys

from historico import URL, clasificacion


def dibujar(ruta, referencia, filas):
    from PIL import Image, ImageDraw, ImageFont

    normal, negrita = ("Arial.ttf", "Arial Bold.ttf") if sys.platform == "darwin" else (
        "DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
    titulo = ImageFont.truetype(negrita, 62)
    etiqueta = ImageFont.truetype(normal, 31)
    dato = ImageFont.truetype(normal, 40)
    marca = ImageFont.truetype(negrita, 40)
    blanco, gris, linea = "#f4f4f6", "#aaadb8", "#32343e"
    podio = {1: "#f6ce77", 2: "#c5cfdf", 3: "#dfa17c"}
    imagen = Image.new("RGB", (1200, 248 + 92 * max(1, len(filas))), "#191a20")
    lienzo = ImageDraw.Draw(imagen)

    def texto(x, y, valor, fuente, color=blanco, ancla="lm"):
        lienzo.text((x, y), valor, font=fuente, fill=color, anchor=ancla)

    texto(48, 80, "Minigolfo", titulo)
    destacado = ImageFont.truetype(negrita, 31)
    inicio = 1152 - destacado.getlength(referencia) - 48
    lienzo.rounded_rectangle((inicio, 49, 1152, 117), radius=16, fill="#e1e4ec")
    texto(1128, 83, referencia, destacado, "#191a20", "rm")
    texto(76, 182, "#", etiqueta, gris, "mm")
    texto(150, 182, "Participante", etiqueta, gris)
    texto(868, 182, "BPB ↓", etiqueta, gris, "rm")
    texto(1152, 182, "Mejora", etiqueta, gris, "rm")
    if not filas:
        texto(48, 265, "Todavía no hay marcas válidas.", dato, gris)
    for i, (puesto, autor, bpb, mejora) in enumerate(filas):
        y = 266 + i * 92
        lienzo.line((48, y - 46, 1152, y - 46), fill=linea, width=2)
        if puesto in podio:
            lienzo.ellipse((45, y - 31, 107, y + 31), fill=podio[puesto])
        texto(76, y, str(puesto), marca, "#191a20" if puesto in podio else gris, "mm")
        if dato.getlength(autor) > 488:
            while dato.getlength(autor + "…") > 488:
                autor = autor[:-1]
            autor += "…"
        texto(150, y, autor, dato)
        texto(868, y, bpb, marca, ancla="rm")
        color = gris if mejora == "0,00%" else "#79dfac" if mejora.startswith("+") else "#ff8c90"
        texto(1152, y, mejora, dato, color, "rm")
    imagen.save(ruta)


def discord(envios, ruta):
    base = envios["baseline"]["ponderado"]
    referencia = f"Referencia {base:.4f} BPB".replace(".", ",")
    filas = []
    for puesto, autor, d in clasificacion(envios)[:20]:
        bpb = d["ponderado"]
        mejora = round((1 - bpb / base) * 100, 2)
        porcentaje = f"{mejora:+.2f}%".replace(".", ",") if mejora else "0,00%"
        filas.append((puesto, autor, f"{bpb:.4f}".replace(".", ","), porcentaje))
    dibujar(ruta, referencia, filas)
    alt = [f"Minigolfo. {referencia}. Gana el BPB más bajo."]
    for puesto, autor, bpb, mejora in filas:
        fila = f"{puesto}. {autor}  {bpb}  {mejora}"
        if len("\n".join(alt + [fila])) > 1024:
            break
        alt.append(fila)
    if not filas:
        alt.append("Todavía no hay marcas válidas.")
    return {
        "allowed_mentions": {"parse": []},
        "content": f"[Ver la clasificación completa y los experimentos en GitHub](<{URL}/blob/main/leaderboard/LEADERBOARD.md>)",
        "embeds": [],
        "attachments": [{"id": 0, "filename": ruta.name, "description": "\n".join(alt)}],
    }

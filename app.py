from flask import Flask, request, jsonify, render_template, send_file
import pandas as pd
from geopy.distance import geodesic
from sklearn.cluster import KMeans
import random
import io
import json
from dateutil import parser
from datetime import datetime, timedelta
from flask import Flask, render_template, request
import webbrowser
from threading import Timer

app = Flask(__name__)
app.debug = True

# ------------------ PARÁMETROS ------------------
velocidad_promedio = 15  # km/h

# ------------------ FUNCIONES AUXILIARES ------------------

def calcular_distancia(p1, p2):
    return geodesic(p1, p2).kilometers

def calcular_distancia_total(ruta, puntos):
    dist = 0
    for i in range(len(ruta) - 1):
        dist += calcular_distancia(puntos[ruta[i]], puntos[ruta[i+1]])
    dist += calcular_distancia(puntos[ruta[-1]], puntos[0])  # regreso a bodega
    return dist

def generar_ruta(puntos):
    indices = list(range(1, len(puntos)))
    random.shuffle(indices)
    return [0] + indices + [0]

def calcular_tiempo(distancia_km):
    return (distancia_km / velocidad_promedio) * 60  # minutos

def calcular_tiempo_total(ruta, puntos, velocidad_promedio):
    distancia = calcular_distancia_total(ruta, puntos)
    tiempo_horas = distancia / velocidad_promedio
    tiempo_minutos = tiempo_horas * 60
    return tiempo_minutos

def calcular_costos_ruta(ruta, matriz_distancias, matriz_tiempos):
    distancia_total = 0
    tiempo_total = 0
    for i in range(len(ruta) - 1):
        origen, destino = ruta[i], ruta[i+1]
        distancia_total += matriz_distancias[origen][destino]
        tiempo_total += matriz_tiempos[origen][destino]
    return distancia_total, tiempo_total

def fitness(ruta, puntos, vehiculos, prioridad="rapidez"):
    distancia_total = 0
    penalizacion = 0
    vehiculo_idx = 0
    tiempo_actual = None
    hora_fin = None

    for i in range(len(ruta) - 1):
        p1, p2 = ruta[i], ruta[i+1]

        if p1 == 0 and p2 != 0:  # inicio de un vehículo
            if vehiculo_idx >= len(vehiculos):
                penalizacion += 10000
                break
            v = vehiculos.iloc[vehiculo_idx]
            try:
                tiempo_actual = datetime.strptime(str(v["hora_inicio"]), "%H:%M:%S")
                hora_fin = datetime.strptime(str(v["hora_fin"]), "%H:%M:%S")
            except Exception:
                tiempo_actual = datetime.strptime("08:00:00", "%H:%M:%S")
                hora_fin = datetime.strptime("18:00:00", "%H:%M:%S")
            vehiculo_idx += 1

            # Penalizar activación de un nuevo vehículo solo en modo "costos"
            if prioridad == "costos" and vehiculo_idx > 1:
                penalizacion += 3000 * vehiculo_idx  

        if p1 != 0 and p2 != 0:
            dist = calcular_distancia((puntos[p1][0], puntos[p1][1]),
                                      (puntos[p2][0], puntos[p2][1]))
            distancia_total += dist
            tiempo_actual += timedelta(minutes=calcular_tiempo(dist))

            if tiempo_actual > hora_fin:
                penalizacion += 5000  # fuera de horario

    return distancia_total + penalizacion

# ------------------ ALGORITMO GENÉTICO ------------------

def crossover(p1, p2, puntos):
    # Tomar un segmento de p1
    start, end = sorted(random.sample(range(1, len(p1) - 1), 2))
    hijo = [None] * len(p1)
    hijo[start:end] = p1[start:end]

    # Llenar con genes de p2 sin duplicados
    pos = 1
    for gene in p2[1:-1]:
        if gene not in hijo:
            while hijo[pos] is not None:
                pos += 1
            hijo[pos] = gene

    # Asegurar inicio y fin en bodega
    hijo[0], hijo[-1] = 0, 0
    return hijo

def mutar(ruta):
    if len(ruta) > 3 and random.random() < 0.2:
        i, j = random.sample(range(1, len(ruta) - 1), 2)
        ruta[i], ruta[j] = ruta[j], ruta[i]
    return ruta

def algoritmo_genetico(puntos, vehiculos, generaciones=100, tam_pob=30):
    # Generar población inicial
    poblacion = [generar_ruta(puntos) for _ in range(tam_pob)]

    for _ in range(generaciones):
        # Evaluar con fitness (distancia + penalización por horarios/vehículos)
        poblacion.sort(key=lambda ruta: fitness(ruta, puntos, vehiculos))

        # Selección elitista
        nueva_pob = poblacion[:tam_pob // 2]

        # Reproducción
        while len(nueva_pob) < tam_pob:
            p1, p2 = random.sample(nueva_pob, 2)
            hijo = crossover(p1, p2, puntos)
            hijo = mutar(hijo)
            nueva_pob.append(hijo)

        poblacion = nueva_pob

    # Mejor ruta según fitness
    mejor = min(poblacion, key=lambda ruta: fitness(ruta, puntos, vehiculos))
    distancia = calcular_distancia_total(mejor, puntos)
    tiempo = calcular_tiempo_total(mejor, puntos, velocidad_promedio)
    return mejor, distancia, tiempo

# ------------------ ENDPOINTS ------------------

@app.route("/")
def home():
    return render_template("index.html")

def calcular_tiempo_estimado(distancia_km):
    horas = distancia_km / velocidad_promedio
    return round(horas * 60)

@app.route("/asignar_rutas", methods=["POST"])
def asignar_rutas():
    prioridad = request.form.get("prioridad", "rapidez")
    file = request.files['file']
    xls = pd.ExcelFile(file)

    df_entregas = pd.read_excel(xls, sheet_name="entregas")
    df_vehiculos = pd.read_excel(xls, sheet_name="vehiculos")

    # bodega
    bodega_row = df_entregas[df_entregas['tipo'] == 'bodega'].iloc[0]
    bodega_coord = (bodega_row['lat'], bodega_row['lon'])

    # entregas sin bodega
    df_entregas_sin_bodega = df_entregas[df_entregas['tipo'] != 'bodega'].copy()
    puntos_entregas = df_entregas_sin_bodega[['lat', 'lon']].values
    n_clusters = len(df_vehiculos)

    # clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(puntos_entregas)
    df_entregas_sin_bodega.loc[:, 'cluster'] = kmeans.labels_

    rutas_resultado = []

    for cluster_id in range(n_clusters):
        cluster_puntos = df_entregas_sin_bodega[df_entregas_sin_bodega['cluster'] == cluster_id]
        coord = [bodega_coord] + list(zip(cluster_puntos['lat'], cluster_puntos['lon']))
        nombres = ['Bodega'] + cluster_puntos['nombre'].tolist()

        if len(coord) < 2:
            continue

        if len(coord) < 3:
            ordenado = list(range(len(coord)))
            distancia = calcular_distancia_total(ordenado, coord)
            tiempo = calcular_tiempo_total(ordenado, coord, velocidad_promedio)
        else:
            mejor_ruta, distancia, tiempo = algoritmo_genetico(coord, df_vehiculos)
            ordenado = mejor_ruta

        ruta_nombres = [nombres[i] for i in ordenado]
        ruta_coords = [coord[i] for i in ordenado]
        ruta_str = "/".join(f"{lat},{lon}" for lat, lon in ruta_coords)
        link = f"https://www.google.com/maps/dir/{ruta_str}"

        vehiculo = df_vehiculos.iloc[cluster_id]
        hora_inicio_str = str(vehiculo.get('hora_inicio', '')).strip()
        hora_fin_str = str(vehiculo.get('hora_fin', '')).strip()
        horario = f"{hora_inicio_str}-{hora_fin_str}" if hora_inicio_str and hora_fin_str else ''

        duracion_min = round(tiempo)

        hora_fin_estimada = "N/A"
        if hora_inicio_str:
            try:
                # Usar parser para detectar automáticamente el formato
                hora_inicio = parser.parse(hora_inicio_str).time()
                # Convertir a datetime de hoy para poder sumarle minutos
                hora_inicio_dt = datetime.combine(datetime.today(), hora_inicio)
                hora_fin = hora_inicio_dt + timedelta(minutes=duracion_min)
                hora_fin_estimada = hora_fin.strftime("%H:%M")
            except Exception as e:
                print("Error parseando hora:", e)
                hora_fin_estimada = "N/A"

        rutas_resultado.append({
            'placa': vehiculo['placa'],
            'conductor': vehiculo['conductor'],
            'ruta': ruta_nombres,
            'coords': ruta_coords,   # 👈 AÑADIR ESTO
            'distancia': round(distancia, 2),
            'tiempo_min': duracion_min,
            'hora_inicio': hora_inicio_str if hora_inicio_str else "N/A",
            'hora_fin_estimada': hora_fin_estimada,
            'link': link
        })

    with open("resultados_temporales.json", "w") as f:
        json.dump(rutas_resultado, f)

    return jsonify(rutas_resultado)

@app.route("/descargar_excel")
def descargar_excel():
    try:
        with open("resultados_temporales.json", "r") as f:
            rutas_resultado = json.load(f)
    except FileNotFoundError:
        return "No se encontraron resultados. Por favor, optimiza las rutas primero."

    df = pd.DataFrame(rutas_resultado)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Rutas")

    output.seek(0)
    return send_file(output, as_attachment=True,
                     download_name="rutas_optimizadas.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

def abrir_navegador():
    webbrowser.open("http://127.0.0.1:5000/")

if __name__ == "__main__":
    Timer(1, abrir_navegador).start()
    app.run(host="127.0.0.1", port=5000, debug=False)

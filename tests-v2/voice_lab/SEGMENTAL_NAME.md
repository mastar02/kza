# WK262-S · Nombre inicial por trayectorias acústicas

Propuesta sintética del 22 de diciembre de 2026. Protocolo fijado antes de
ajustar. La hipótesis es que el orden y la duración local de cuatro etapas
permiten distinguir un vocativo de un nombre rival mejor que promediar
ventanas. Sólo se observará el primer cruce en sombra. No se habilita
captura, escucha, respuesta, seguimiento ni actuación.

## Población y supervisión

El llamador autentica ambas réplicas de WN3-A con
`wake_alignment_store.load`, productor
`892e17c23135e1613eaf7e24185400c4f927f12b` y SHA-256
`2a9f5a444150501000cdde919db47d664eaa66a453e1974246672bb91b3fd50d`.
Exigir las 3.240 filas en orden WLA2 (por clave) seguido de WN2 (por
grilla), duraciones no vacías y tokens completos en orden, sin PCM duplicado
ni colisiones con relleno. Las marcas de Piper sólo supervisan el ajuste.
No estiman fronteras de habla humana. Conservar los destinos 0, 7, 14, 21,
28 y 35 íntegros fuera del ajuste y de toda calibración. Comprobar su
integridad sin extraer sus características ni puntuar la reserva en fit.

| Primer token y roles | Ajuste | Reserva |
| --- | ---: | ---: |
| name en on/off | 648 | 72 |
| name en negative, payment, retract_on/off | 1296 | 144 |
| rival en rival | 324 | 36 |
| lead en quote | 324 | 36 |
| on u off en bare | 324 | 36 |
| Total | 2916 | 324 |

Bare aporta 144/180 on/off en ajuste y 36/0 en reserva. Una cita contiene
name posterior a lead. Sólo los dos primeros renglones llevan nombre
inicial. Mantener recuentos por rol. Un cruce con nombre inicial en los
cuatro roles de rechazo mide acústica y no suma pedidos recuperados.
Una fila por onda, sin multiplicar por réplicas, perfiles de otra fila ni
cruces repetidos. Voces, familias y perfiles no son ensayos independientes.

## Receta única

1. PCM mono S16 a 16 kHz dividido por 32768 en float32. Completar a la
   derecha con ceros hasta el siguiente bloque de 1280 sólo al preparar
   cada señal WN2. Usar LM1 de `mel_causal.features` con estado nuevo por
   señal. A las 24 bandas cada 320 muestras sumar su diferencia respecto
   del paso anterior (cero inicial). Usar float64 tras el frente.
2. Diez clases. El centro del paso i es 320i + 160. Fuera de símbolos
   vale B, fondo. En el primer símbolo name o rival dividir el intervalo
   semiabierto en cuatro partes iguales, asignando N1…N4 o R1…R4 por la
   parte que contiene el centro. El resto de símbolos es O, otra voz o
   continuación, incluido el nombre citado. Ajustar usando sólo pasos
   completos del PCM sin relleno. Exigir soporte de las diez clases.
3. Estimar medias por clase y una varianza diagonal común por coordenada
   con los residuos de todas las clases, divisor número total de pasos,
   mínimo 1e−6. Igual peso por paso, sin probabilidades a priori. Usar la
   log-verosimilitud gaussiana de cada clase menos la de B. Incluir O
   como competidor desde cualquier comienzo y después de un rival.
4. Para cada final t maximizar la suma sobre B* N1 N2 N3 N4, con entre
   1 y 12 pasos consecutivos por etapa. Restar el máximo entre B* O*
   y B* R1 R2 R3 R4 O* con las mismas duraciones del rival. B y O
   permiten cero pasos. Resolver por programación dinámica sin reiniciar
   una trayectoria tras O o R. No hay recorte por VAD ni lectura futura.
   Una hipótesis de fondo prolongado aún puede confundir una cita, por
   eso se conserva ese control.
5. Al cierre de cada bloque de 80 ms tomar el máximo de los márgenes de
   los cuatro finales de paso de ese bloque que completaron el nombre y
   contienen al menos una muestra distinta de cero en su último paso.
   Restar el corte. Sin finales válidos devolver −1. Sólo un primer
   margen estrictamente positivo produce aviso. Un empate no cruza.

## Calibración y prueba de descarte

Repartir los 54 grupos de ajuste en tres conjuntos por rango ascendente
módulo tres. Cruzar con las tres voces. En cada uno de los nueve pliegues
puntuar sólo la intersección (324 filas), entrenar excluyendo tanto esa
voz como ese conjunto (1296 filas). Mantener juntos los nueve roles y
ambos perfiles. Para el corte de cada pliegue repetir la exclusión dentro
de su entrenamiento sobre las dos voces y dos conjuntos restantes. Son
cuatro ajustes internos de 324 filas cada uno. No compartir parámetros
aprendidos entre pliegues.

El corte es el máximo de cero y el mayor pico por onda de rival, bare y
quote fuera de pliegue. Registrar el resultado externo con esos cortes
internos y una curva descriptiva externa en cortes fijos 0, 1, 2, 4, 8,
16, 32, 64, 128 y 256. No elegir desde esa curva. Para el modelo final
aplicar la misma regla de máximos a las 972 negativas externas y reestimar
los parámetros con las 2916 filas. La calibración final no estima
generalización. No mover parámetros por resultados en reserva o traslado.

`fit(bank, spans)` devuelve modelo e informe agregado. `model.fingerprint()`
sella receta, pesos, interceptos y corte. `scores(pcm)` devuelve márgenes
float64 por bloque de PCM completo. `first(pcm)` da índice de cierre base
uno o None. `scan(pcm)` devuelve ambos en ese orden. No recibe referencias
ni identidad. No se guardan artefactos. Controlar igualdad de sello entre
ajustes, invariancia exacta al truncar futuro en cierres de 80 ms y cero
avisos en silencio digital.

El ejecutor externo verificará cada banco sin recalibrar. Descartar ante
cualquier control nuevo expuesto, pérdida individual, adelanto inseguro,
menos de cinco ganancias netas de pedidos en HF2, ninguna ganancia en
reserva o en WN4-V2, o p95 de cálculo por bloque superior a 80 ms. Un
resultado favorable sólo justificaría medir un recorrido sintético íntegro.

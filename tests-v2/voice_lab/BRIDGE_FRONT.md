# BA2 · Evidencia acústica antes de una lectura adicional

Protocolo propuesto el 16 de diciembre de 2026 UTC sobre `bf8bfc01`.
Solo señales sintéticas locales. No se conecta a servicios de la casa.

## Hipótesis y unidad

La prueba [BA1](BRIDGE_ADMISSION.md) agregó 117 publicaciones. Sesenta
fueron controles. Una pregunta pendiente es cuánto se puede retirar
**antes de conocer una palabra**, preservando las ganancias de esos
comprobantes. Comparamos la persistencia temporal de P12 y el apoyo
simultáneo, aun débil, de las vías ordinarias. Dos ritmos de un modelo
no son dos modelos independientes. Una negación dirigida a Nexa puede
tener un prefijo acústico indistinguible del de una orden.

Se congela el BA1 completo de `78f197593086a31b8dc10893186902aa057f30c1`,
SHA-256 `b58cadba8f2b9ff6f7e7339cdb6d01c8b088af43b901cd7de73d61bdb9dd2246`.
Ajuste, guardia y primera reserva tienen respectivamente 348, 576 y
280 señales, con 39, 45 y 33 aportes. Mantener los 312 originales.
Verificar los 57 archivos de procedencia, los tres bancos y los tres
cachés de inferencia de BP1. Recalcular la correspondencia de cada muestra
con la trama y la traza. Los resultados son de versiones históricas,
no se trasplantan al cerebro actual.

## Cálculo fijado antes de medir

Para cada publicación adicional verificada por BP1 identificar el primer
cruce P12 de 0,90 (índice cero) y la decisión de captura a partir del
inicio del recorte más 24 tramas. Exigir una distancia de 3 a 10 tramas,
como en BP1. Las recetas reciben únicamente cinco números por trama de
80 ms, hasta el instante de esa decisión, inclusive. No reciben texto,
identidad de caso ni sala, lectura, arbitraje posterior, hora final,
etiquetas o resultados. Se usan comparaciones inclusivas en f32.

1. `all` conserva el conjunto original de aportes de BA1.
2. `voice` exige dos tramas consecutivas con VAD ≥ 0,35 y RMS ≥ 0,002
   entre diez tramas antes del cruce y dos después, ambos inclusive.
3. `sustained` exige lo anterior y al menos dos tramas consecutivas de
   P12 ≥ 0,90 desde el primer cruce hasta la decisión.
4. `support` exige lo anterior y en por lo menos una de las tramas con
   P12 ≥ 0,90 una puntuación de la vía primaria ≥ 0,10 o de la vía de
   ritmos ordinarios ≥ 0,1375. Es un cuarto de sus umbrales respectivos.
5. `strong` exige lo mismo con la mitad de esos umbrales (0,20 o
   0,275), y tres tramas consecutivas de P12 ≥ 0,90.

El apoyo no habilita nada por sí solo. El primer cruce, la grabación,
el verificador y la cola terminal se mantienen fijos. Los cinco grupos
son anidados. No escoger otra constante ni modificar el criterio en
función de las reservas. Medir aparte pérdidas y ganancias por banco,
los tres perfiles de respuesta y los controles sin nombre inicial
frente a los dirigidos. No sumar tres perfiles como tres viviendas.

## Criterio y límites

Solo un contraste que conserve los aciertos adicionales de BA1 en cada
banco y perfil, gane en ajuste y primera reserva en los tres perfiles,
no presente derivaciones inseguras, duplicadas o sin acreditar, y no
incorpore **ninguna** lectura de control frente a la vía ordinaria
merecerá un ensayo nativo. También separar los controles admitidos, los
que generan respuesta, llamadas y efectos. El cambio de activaciones
se informa aun cuando todos los controles hayan quedado en silencio.

El ejercicio es una proyección condicional sobre comprobantes ya
publicados. El filtrado del prefijo se puede calcular antes de enviar
a transcribir, pero el conjunto de partida depende de condiciones
posteriores. No mide verificaciones descartadas antes de publicar, una
sesión continua, cómputo ahorrado, competencia real de salas ni una
tasa por hora. No autoriza cambios en producción ni en los permisos.

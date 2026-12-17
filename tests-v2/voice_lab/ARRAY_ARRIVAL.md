# PR8 · Llegadas dentro del cuadro, ecos y desfase entre salas

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Protocolo previo
sobre `be63d61d`. Laboratorio local, sólo ondas sintéticas ya conocidas
de ajuste. No es una medición de las distancias, retardos, respuestas
impulsionales ni relojes de la instalación. No habilita activaciones,
acciones ni asignación de sala. No cambiar los modelos de producción.

## Pregunta

En [PR7](ARRAY_NOISE.md), el caso de ganancia incluía diferencias de
80 y 160 ms entre canales. Una demora acústica puede ser menor que
un cuadro de 80 ms. Cuando el canal lejano es más fuerte, ¿cuánto
cambia la selección al conservar diferencias de sólo unas muestras?
¿Permite la primera llegada de la señal común identificar la sala, y
cuánto depende esa indicación de que los cuatro relojes estén alineados?
Separar estos contrastes de una comparación puramente léxica.

## Señales y orden

Conservar las 72 ondas de [PR5-A](ARRAY_TEMPO.md), los perfiles,
el manifiesto y los pesos de los detectores a través del mismo contrato
de caché de PR7. Usar siempre `index = 4 × i + 1`, `gain`. Hay 51
pedidos y 21 controles. Para cada fuente y cada mezcla, cuatro canales
F32 de 16 kHz del mismo largo que la onda, sin recortes ni montajes
entre fuentes. El rol cero es el origen del pedido. En los controles
no hay destino autorizado. Comprobar cada huella con una implementación
independiente. Exigir identidad total del control de cuadros con PR5-A.

Conservar el flujo xorshift32 de signos de PR7 por rol, amplitud
previa al amplificador 0,002. Factores de señal `1 / 0,47 / 0,27 / 0,15`
y ganancias `0,55 / 1,95 / 1,10 / 1`. En F32 redondear las operaciones
en el orden indicado, sin FMA ni saturación. Aplicar el retardo D en
muestras, conservar ceros antes del origen. Para cada muestra n y rol r,
`x(k) = source[n - D[r] - k]` si existe y cero en otro caso.
`y = gain[r] * (signal[r] * voice + noise[r,n])`.
Usar exactamente estas cinco mezclas en este orden.

| Nombre | D por rol | Voz |
| --- | --- | --- |
| `frames` | 0 / 1280 / 2560 / 1280 | x(0) |
| `direct` | 0 / 112 / 272 / 432 | x(0) |
| `attenuated` | 0 / 112 / 272 / 432 | 0,75 × x(0) |
| `echo` | 0 / 112 / 272 / 432 | directa atenuada con dos reflexiones |
| `skew` | 224 / 112 / 352 / 672 | misma mezcla con ecos y reloj desplazado |

Para las dos últimas mezclas, `voice = (0,75 × x(0) + 0,1875 × x(A[r]))
− 0,0625 × x(B[r])`, con A = 113 / 163 / 229 / 281 y
B = 347 / 461 / 557 / 631 muestras. El desplazamiento sólo cambia la
posición relativa de la señal compartida. En el último contraste el
canal más temprano ya no es el más cercano. No es una estimación de
deriva USB, ruido conversacional ni de la reverberación de la vivienda.

## Detector y arbitraje

Ejecutar Silero y OpenWakeWord del laboratorio nativo una vez por
huella, conservar prueba de identidad de la señal y serie de detector.
Exigir coincidencia de todas las trazas de `frames` contra PR5-A.
Usar `Policy::Desk`, árbitro normal de la revisión elegida y ritmos
adicionales sólo en escritorio. Conservar el doble de verificación de
PR5-B que aprueba las consultas de contraste. No hay STT, intérprete
ni conexión a dispositivos. No contar una publicación como una orden
ejecutada. Mantener la ventana y los pesos operativos.

Para cada una de las 360 mezclas, situar por turnos el rol cero en las
cuatro posiciones por rotación circular 0 a 3 y para cada rotación
aplicar el orden del caso trasladado a las salas y su inverso.
Total 2.880 cronologías. Separar primer cruce de cada sala, primera
sala publicada, sala clara acertada o errónea, conflicto, ausencia de
entrega y múltiples publicaciones. Contar por separado exposiciones
de controles. Contrastar por identidad `frames → direct`,
`direct → attenuated`, `attenuated → echo` y `echo → skew`, sin sumar
órdenes de llegada ni rotaciones como observaciones independientes.
Informar sensibilidad al orden de llegada dentro de una rotación.

## Llegada relativa sin etiquetas

En cada mezcla calcular aparte un contraste sin usar el detector.
Ordenar las cuatro entradas una vez según la permutación del caso de
PR5-A. El estimador sólo conoce cuatro señales y la tasa de muestreo.
No conoce nombre de sala, orden de origen, tiempos de palabra, señal
limpia, intención ni etiquetas. Sin acceso a datos de la casa. Usar
GCC-PHAT con NumPy FFT en doble precisión sobre las señales enteras,
sin ventana. Longitud de FFT igual a la primera potencia de dos al menos
igual a dos veces el número de muestras. Retener frecuencias cerradas
entre 200 y 5.000 Hz y productos cruzados de magnitud mayor que 1e−12.
Para cada par i menor que j usar `conj(Xi) × Xj` dividido por su
módulo en esas frecuencias y cero en las restantes. Un retardo positivo
significa que j llega después. Comparar los máximos de la correlación
real, sin valor absoluto, entre −800 y 800 muestras. Exigir máximo
único, superior a 0,05 y al menos el doble del mayor rival fuera de
±8 muestras del máximo. Ante silencio, empate, borde del intervalo
o evidencia insuficiente, abstenerse. Para el diagnóstico exigir las
seis parejas fiables y cierre de todos los triángulos con residuo
absoluto de a lo sumo ocho muestras. Indicar un canal sólo si aventaja
a los otros tres al menos en 64 muestras. Comprobar invariancia al
orden de entrada al menos en una prueba de todas las permutaciones.
No calibrar ni seleccionar umbrales después de ver resultados.

Informar aciertos, errores, abstenciones y costes de este experimento
por mezcla, una vez por fuente. Contar indicaciones en controles sin
atribuirles autoridad. Cualquier error de sala, dependencia del orden
de presentación o pérdida de cobertura impide recomendar la estimación
como reemplazo del árbitro. Una coincidencia bajo reloj común no
prueba que los USB estén sincronizados en producción.

## Reproducción previa del control

Antes de medir las cinco condiciones, el validador del control original
`rc40pr5a2` rechazó el nuevo árbol. De los archivos fijados por PR5-A
sólo cambió `hw/onnx/mod.rs`, con el módulo `peer` y la extracción
de `Silero::from_session`. Se repite PR5-A en `e7b27822` y se exige
que plan, índices, trazas, prueba de consumo, banco de ondas, modelos
y resumen concuerden íntegramente con el informe histórico fijado en
`array_contrast.CACHE`. No se permite ignorar el sello del adaptador
ni cambiar el validador viejo. Ejecutar PR8 sólo si la nueva producción
y su repetición pasan. Usar el validador vigente sobre ese nuevo sello.

Cada escena produce una sola estimación ciega. Medir su tiempo de pared
con el reloj monotónico de alta resolución, sin contar la mezcla, el
detector ni el acceso a archivos. Al verificar, rehacer la estimación
y exigir las mismas seis parejas, residuos y decisión. Sólo validar
el formato y el sello del coste original. Informar aparte el primer
cruce admitido por canal, empates dentro del cuadro, primera sala
publicada, cobertura de la voz directa sin las reflexiones y decisión
de sala. Mantener las rotaciones y las inversiones emparejadas.

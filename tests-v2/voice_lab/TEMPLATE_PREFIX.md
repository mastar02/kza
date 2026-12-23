# DT751 · Comparación causal del nombre con ejemplos sintéticos

Protocolo exploratorio del 23 de diciembre de 2026 UTC, antes de extraer
vectores o medir este candidato. Base de laboratorio `6bc193d4`. Sin
perfiles personales, grabaciones domésticas, red ni contactos con la casa.

## Hipótesis y alcance

En [NV712](JOINT_WEAK.md), las tres lecturas de la primera ventana débil
cerrada recuperaron tres de las 16 oportunidades de BA1. No recuperaron
apagados ni pedidos en HF2 o WN4. El ensayo anterior de
[WK262](SEGMENTAL_NAME.md) dividía fonemas aproximados en cuatro etapas
con una media por etapa. Una consonante breve puede perderse en una media.
Se probará si una trayectoria que conserva el orden de 24 pasos y permite
cambios de duración en cada par de pasos generaliza a otras síntesis.
El aviso se compara primero aislado y luego como primer cruce entre DT751
y P12 a 0,90. No sustituye una autorización ni decide una intención.

## Ajuste por voz sintética y familia

* Verificar ambas réplicas WN3-A con el productor y SHA de WK262.
  Usar exactamente `segmental_name._checked`. De 3.240 ondas quedan 2.916.
  Los seis grupos reservados 0, 7, 14, 21, 28 y 35 nunca intervienen
  en el ajuste ni en el corte. No leer sus características. Los ensayos
  de transferencia ya se han estudiado, por lo que no son datos inéditos.
* S16 mono a 16 kHz convertido a f32 dividiendo por 32768. Añadir sólo
  durante la preparación de las ondas WN3-A el silencio final necesario
  para completar el último bloque. Usar `mel_causal.features` desde el
  comienzo de la onda, 24 bandas por paso de 320 muestras. Cálculo en
  float64 a partir de allí. Para cada paso restar su media entre bandas
  y dividir por el máximo entre la norma L2 del residuo y 1e−6.
* Como plantillas usar sólo los roles on y off como positivos, rival,
  bare y quote como competidores. Para el primer token de cada ejemplo
  conservar los pasos completos del PCM sin relleno con centro 320i+160
  en el intervalo semiabierto de la alineación. Interpolar linealmente
  cada banda **antes** de centrar y normalizar a 24 pasos incluyendo los
  extremos. Con un solo paso, replicarlo. Una ausencia de pasos invalida
  el ajuste. No seleccionar símbolos interiores de la frase.
* Familia igual al índice del grupo en `segmental_name._GROUPS` módulo 3.
  En cada celda de voz, familia, perfil y rol hay 18 trayectorias.
  Conservar las dos con menor suma de distancias cuadráticas respecto
  a la media de las 18, desempate por índice en las 2.916 filas.
  En total 72 plantillas positivas y 108 competidoras.
* Calibración cruzada con las nueve particiones de `segmental_name._folds`.
  Para cada onda excluir simultáneamente su voz y su familia completas,
  incluidas sus plantillas y medias. Quedan 32 positivas y 48 rivales.
  Puntuar una vez cada una de las 2.916, aun si el VAD se abstiene.
  Incluir los cuatro roles con nombre inicial y desenlace de rechazo
  en el diagnóstico, separados de los 648 pedidos on y off. Usar el
  máximo entre cero y el décimo mayor pico de los 972 controles sin
  nombre inicial (rival, bare y quote). Una ausencia tiene pico −1.
  Exigir cruce estricto. El límite de nueve controles sirve para explorar
  la transferencia. No autoriza activaciones. Tras calibrar usar todas
  las plantillas sin retocar el corte. Verificar el sello y la igualdad
  del ajuste en dos procesos. Excluir coincidencias de PCM entre el ajuste
  y los otros bancos, en crudo y con relleno WN3-A.

## Alineación por prefijo

Una señal se analiza sin etiqueta, texto ni reloj futuro. Obtener f,
índice desde cero del primer bloque de 1.280 muestras en que se cierra
un bloque de Silero con probabilidad al menos 0,35, mediante
`wake_address_front._first` y ONNX Runtime 1.24.3. Si no existe f, no
proponer. Considerar sólo comienzos de trayectoria entre 4f−12 y 4f+8,
ambos incluidos, contando pasos desde cero y truncando a la señal.
Tomar como último cierre posible el fin del bloque f+12 o el final de
la onda si termina antes. No completar ese tramo en transferencia.

Para cada plantilla usar coste c(i,j) igual a 1 menos el producto escalar
de los vectores, truncado a [0,2]. En esta recurrencia i y j cuentan
pasos **consumidos**, con vectores en los índices i−1 y j−1. D(0,j)
es cero para los comienzos autorizados. Los demás bordes son infinitos.
Para i,j positivos, D(i,j) es el mínimo de los caminos válidos siguientes.

* D(i−1,j−1) + c(i,j)
* D(i−1,j−2) + (c(i,j−1) + c(i,j)) / 2
* D(i−2,j−1) + c(i−1,j) + c(i,j)

Usar D(24,j)/24. Para cada cierre j, p y r son los mínimos entre
positivas y competidoras. Su margen es min(0,5, r) − p. Un final sin
camino o con el último paso PCM enteramente nulo no participa.
En cada cuadro de 80 ms desde f hasta f+12 tomar el máximo de sus
cuatro cierres, con piso −1. Una posición anterior a f queda a −1.
El primer margen mayor que el corte da el único aviso, numerado desde
uno. Exigir correspondencia por prefijos frente al cálculo por lotes.
Medir tiempos de CPU y pared del cálculo en laboratorio. Una evaluación
por bloques o por lote no mide la demora real de streaming.

## Validación y descartes

Usar los mismos 1.204 casos de [BA1](SEGMENTAL_BA1.md), 512 de HF2 y
384 de WN4 de [WK264](SEGMENTAL_GRID.md) que NV712. Recalcular o comprobar
la referencia P12 por posición y huella contra el informe sellado
`16a3bf1b5c49c05bf4389eba1a4e772f5a4a0490d1440a06bc744e288633f766`.
Conservar sus primeros avisos incluso si el candidato no aporta.
Aplicar los informes y vetos por tiempos y grupos de esos bancos.
Ejecutar ida y vuelta con el mismo orden de bancos, invirtiendo las
ondas, y comparar las huellas de todas las curvas y primeros avisos.
Contar también cuántas oportunidades no tuvieron VAD y en cuántas no
hubo cruce a tiempo. No mezclar esos motivos ni sumar oportunidades
entre dos recorridos. Las exposiciones no se interpretan como falsas
acciones ni como falsos positivos por hora en una casa.

Vetan cualquier discrepancia, regresión, nuevo control expuesto, adelanto
inseguro y los bloqueos de la unión de `joint_weak_policy.blockers`
de la revisión de base. Para continuar también se exige alguna ganancia
en apagados de reserva F02, cinco avisos oportunos más en HF2 y ganancia
en WN4. No se cambia el criterio retrospectivamente si un grupo ya está
saturado. Incluso una mejora exigiría después la validación nativa del
reloj, nuevas voces, conversaciones y órdenes completas en una casa
simulada. Ninguna rama del ensayo se incorpora al controlador doméstico.

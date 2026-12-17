# WE2 · Distancia temporal al nombre y a sus competidores

## Hipótesis del 17 de diciembre de 2026 UTC

Prerregistro de laboratorio. Siete de dieciséis pedidos de apagado
literal de [BA15](ADDRESSED_CONTROLS.md) no tuvieron detección en el
brazo corriente. Antes de atribuirlos al detector, separar cruce ordinario
de umbral, detección, selección y publicación. Un cruce y una activación
son medidas diferentes. Evaluar si el desfase de la pronunciación se
puede tolerar con alineación temporal de los vectores de openWakeWord,
sin modificar la captura ni reconocer habla continua.

BA15 ya se observó. Tratarlo como contraste diagnóstico de transferencia,
nunca como validación independiente. Desconocemos el fin fonético del
nombre y la separación exacta de sus fonemas. No abrir nuevas reservas
ni utilizar sus resultados para elegir umbrales. Ninguna señal de la
casa, salida de un modelo de lenguaje, transcripción ni acción entra
en este ensayo. Usar únicamente las señales artificiales especificadas.
Ningún artefacto de este estudio concede permiso para publicar un pedido.

## Plantillas y distancias

1. Sintetizar dos veces las 1.548 ondas fijas con el inventario, perfiles,
   locutores, ruido, frontal y modelo acústico de
   [contraste v2](WAKE_CONTRAST_V2.md). Exigir igualdad de etiquetas,
   huella de PCM y vectores. Identificar las voces y modelos por sus
   SHA-256 ya fijados. Usar CPU sin otras entradas. Conservar por onda
   los 76 vectores consecutivos de 96 componentes en float32.
2. Sólo en los ejemplos de entrenamiento de cada ajuste, para los roles
   `initial` y `rival`, tomar la ventana de doce vectores cuyo final
   esté más cerca del inicio más 0,80 segundos multiplicados por el factor
   de duración de esa fila. Elegir el final menor en empate. Normalizar
   cada componente por su media y desviación poblacional en estos
   recortes, con piso 0,000001. Usar float64 en el cálculo.
3. Separar los dos roles, tres perfiles y dos estilos de puntuación
   según la paridad del par del inventario. En cada uno de los doce
   grupos elegir el medoide por menor suma de distancias a los demás
   recortes del grupo. Desempatar por el índice original más bajo.
   No consultar roles, rótulos, inicio, duración ni identificadores al
   recorrer la señal a evaluar.
4. Probar dos brazos cerrados, diagonal y elástico. Coste local medio
   cuadrático en 96 dimensiones. Camino de (0,0) a (11,11), coste
   acumulado mínimo dividido por doce, incluidos ambos extremos.
   La diagonal sólo admite avanzar los dos índices juntos. En elástico
   admitir además avanzar uno de los dos por vez con coste adicional
   0,05 por cada paso lateral, dentro de |i − j| ≤ 2.
   Cada brazo elige sus propios medoides y corte con las mismas reglas.
   Para una ventana el margen es la menor distancia a rival menos
   la menor distancia a inicial. Redondear a ocho decimales el margen
   antes de comparar. No alinear atravesando otras ondas. Evaluar cada
   final de ventana posible desde el cuadro doce, con paso de uno.

## Calibración y controles

Usar los doce pliegues de `adapt_name._grid` y `_folds`. Para evaluar
una combinación de voz y grupo de continuación, excluir **ambos**
de todo el ajuste, incluidos normalización y corte. Mantener juntos
los perfiles. Dentro del conjunto que queda, usar sus seis pliegues
para obtener un máximo por onda ajena a cada ajuste interno. El corte
es el mayor entre cero y el máximo de estos picos en los roles rival,
aislado, mención o ambiente. Para el modelo global usar los picos
externos fuera de ajuste de los doce pliegues con la misma regla.
Exigir que cada onda se evalúe exactamente una vez en la partición que
le corresponde. No comparar picos tomados durante el ajuste con los de
una reserva. Registrar también la separación de positivos y negativos
fuera de ajuste, sin aflojar el corte después de observar los resultados.

Usar cruce **estrictamente** superior al corte. Una onda aporta un
solo primer cruce, incluido el prematuro o uno cercano a la cola.
Por brazo y rol contar cobertura, prematuros antes o en el inicio,
primeros cruces tardíos y parejas ganadas y perdidas. Separar la región
de interés de 0,16 a 1,60 segundos después del inicio. Es una banda de
tiempo del ensayo, no una frontera del nombre. Evaluar el error de
reducción y las decisiones frente a una implementación independiente y
comprobar que cambiar el futuro de la onda no altera el pasado.

## Transferencia a BA15

Congelar ambos modelos por huella **antes** de puntuar las ondas de
BA15. Verificar el banco, las 1.152 ondas, el sentido del recorrido y
las capturas originales con `addressed_inputs.load`. Comparar el brazo
corriente en los mismos identificadores. Separar cruces primarios o del
banco, detecciones, selecciones y publicaciones de la captura previa de
los nuevos cruces acústicos. Medir tanto los cruces brutos como el
incremento de cada alternativa como complemento del detector existente.
No simular que un cruce equivale a publicar. Distinguir pedidos,
apagado literal, resto de intenciones y controles con y sin destinatario,
incluyendo negaciones, menciones y competidores. Contar nuevos cruces en
**cada** onda de control, incluso en controles que ya tenían alguna
actividad. Informar del primer cruce perdido o adelantado y de la
completitud de los recortes originales.

Para considerar otro experimento de captura, exigir recuperación
potencial de al menos un apagado sin detección ni cruce ordinario,
sin nuevos cruces en controles previamente sin cruce, adelantos sobre
controles, cruces antes del inicio ni pérdida de pedidos previamente
cubiertos. El brazo elástico además debe mejorar a la diagonal. Medir
tiempo de inferencia sin el frontal, consumo de proceso y memoria,
incluido el coste de una ventana aislada. Si se bloquea la propuesta,
conservar el resultado negativo sin promocionar otra regla a posteriori.
No cambiar la sensibilidad de ninguna sala.

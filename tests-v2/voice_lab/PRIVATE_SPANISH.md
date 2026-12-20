# RT55-U · Dos lecturas españolas dentro del servicio local

Protocolo de laboratorio del 20 de diciembre de 2026. Esta prueba mide la
entrega del diagnóstico y su coste. No mide autorización, ejecución doméstica
ni exactitud sobre conversaciones reales. Se conocían resultados previos de
los mismos motores y clips al seleccionar este subconjunto.

## Muestra y orden

Usar las primeras entregas sintéticas A de VD54 en el intervalo canónico
de 5120 a 64 000 muestras a 16 kHz. De 113 pedidos y 85 controles, cumplen
87 y 59. Elegir dos pedidos y dos controles por cada combinación de tres
voces y dos perfiles según `private_spanish_inputs.py`. Incluir las cuatro
entregas de la fórmula local de apagado de referencia. No elegir según una
lectura ni reemplazar errores. El SHA-256 de la lista ordenada de 24 tuplas
de posición, longitud, huella PCM, familia y tipo de entrada es
`e7dccc485c7d1cf3f991fcdafd00e7fbd87639ae8db9bf0fd860397c42be228d`.

Compartir en cada proceso el servicio real sobre un socket Unix privado.
A pide la revisión de CPU, ambos ritmos y la sonda literal. B solicita
también dos lecturas del transductor español, una sobre la misma onda
y otra con 160 ms digitales delante. No tomar señal vecina. Mantener el
presupuesto de 18 s, el de repetición acústica de 2 s y el de la pareja
de 210 ms. Registrar aparte la preparación en frío. El único cliente de
prueba llama a Transcribe en modo REVIEW. No hay conexión a la casa.

Recorrer las posiciones en orden ascendente, AB en las pares y BA en las
impares según el índice de la lista desde cero. En otro proceso invertir
el orden de las posiciones y el de los brazos de cada par.

## Interpretación

Verificar que el mensaje previo coincida al quitar sólo la duración de la
inferencia y la pareja adicional. Diferenciar fallo de transporte, lectura
ausente, respuesta inválida y cambio. Comparar las latencias de llamadas
completas emparejadas y el tiempo nativo. Separar la primera pareja de
llamadas y conservarla en el inventario total. Comparar también la presencia
de la pareja y sus ocho códigos entre procesos. Un par de silencios
explícitos tiene ocho ceros. La ausencia no equivale a dos silencios.
Ningún código autoriza una acción. Una coincidencia de superficie en un
control puede indicar que el intervalo o el lector perdió contexto.

Reconstruir cada informe a partir de las observaciones y la identidad de los
insumos. Comprobar las huellas publicadas antes de cruzar pasadas. Conservar
sólo resultados cerrados, sin texto, sin huellas de texto y sin copia de
audio en los informes. Una diferencia o un fallo no justifica excluir una
posición. Una prueba de 24 pares no establece un percentil poblacional.

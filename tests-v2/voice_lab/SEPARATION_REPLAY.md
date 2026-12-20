# SS120. Primera entrega tras separar voces

El 20 de diciembre de 2026 ya se conocían las cifras de SS114 para BA1.
Ese material sirve para comparar cambios por posición. Las etiquetas de
evaluación se usaron antes, por lo que esta medición es una regresión.

## Entradas y alcance

Se conserva el primer intento fallido de SS98 y su descarte. Los controles
adicionales de SS114 recorrieron las particiones en orden directo e inverso.
Dentro de cada partición se conserva el orden. Esto lo acredita el registro
del lanzador. El análisis coteja los tres archivos de cada control contra
el original, con igualdad de eventos fuera de los tiempos en las dos
repeticiones. Las dos lecturas del filtro sí invierten las posiciones.

Para cada uno de los 1.204 casos, usar la primera entrega de la referencia
y las de las tres transformaciones selladas, sin rellenar los huecos con
otro método. Si hubo una segunda entrega, cuantificar esa situación sin
usarla para mejorar el primer resultado. Conservar las dos lecturas de
Turbo por separado y verificar cliente, servicio, identidad, posición,
señal, calidad y tiempos. Las dos pasadas invierten el orden global. Cada
una genera una única lectura a disposición del simulador por entrega.

## Simulación

Usar el doble de FT63 con una sala, el estado inicial de la matriz y sin
propuesta del modelo. Reproducir tipo de activación, puntaje, verificador,
extremos, continuidad según el recibo de cola y veto de comienzo cortado.
El reloj simulado usa 240 ms desde el cierre y suma la duración del
recorte para el límite de antigüedad. Registrar la falta de una lectura
si el doble solicita otra. Comparar altas y bajas por posición y por brazo,
conservando controles, negativas, ruido y voces superpuestas.

Las transformaciones procesan ondas completas. Su tiempo de cómputo y la
latencia de la RPC se miden por separado. Las métricas no acreditan
detección en vivo, continuidad de audio en varias salas, cancelación de
la reproducción real, ni una acción en la casa. Ningún artefacto autoriza
promoción, reduce los requisitos de corroboración o habilita usar el
audio de fondo como pedido.

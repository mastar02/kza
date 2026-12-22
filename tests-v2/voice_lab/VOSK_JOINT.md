# VK664 · Qué cuesta ejecutar los dos detectores juntos

Ampliación del protocolo [VK658](VOSK_PREFIX.md), antes de consultar sus
resultados. Se conserva el ensayo, sin cambiar ondas, formas permitidas,
etiquetas, plazo, orden de visita ni criterios de veto. La primera
medición cronometró Vosk mientras P12 se evaluaba por separado. No
permite afirmar que el primer aviso conjunto cumpla el plazo.

Para medirlo, iniciar un lector incremental de P12 en cada onda. Avanzar
Vosk y a continuación P12 con el mismo cuadro dentro del mismo hilo en
una CPU lógica de Linux. Comprobar el primer cruce de P12 sobre cada onda
frente al lector completo. Medir el tiempo hasta el primer aviso de
cualquiera de los dos, cuadro a cuadro, incluyendo la creación del
decodificador y el reinicio de P12 en el primer avance. Los modelos ya
están cargados. Eliminar el decodificador al cerrarse su lectura. Si Vosk
se cierra sin aviso y aún no cruzó P12, seguir midiendo sólo P12.

Para poder comparar los brazos por separado, completar las lecturas
pendientes aunque la unión haya terminado. No se imputa al plazo de la
unión la limpieza posterior a un cierre anticipado por P12, el cálculo
de los resultados individuales restantes ni el cotejo del lector completo.
Informar cantidad y máximo además de p50, p95 y p99 por rango más próximo.
Descartar si el p99 de Vosk incluido el arranque llega a 80 ms en una
pasada de un banco. Aplicar además a la unión el mismo veto con los
tiempos de ejecución conjunta. Informar el máximo de memoria del proceso
completo, sin atribuirlo a un brazo. Los tiempos corresponden al
laboratorio, sin el resto de la etapa de captura ni la transcripción.

Se comprueba la representación canónica de S16 en toda la onda. Si
termina la lectura antes del último cuadro, la revisión del resto no
entrega ese sufijo al decodificador. El cero negativo carece de
representación distinta en las entradas enteras del banco. Un cierre con
la misma hipótesis que el parcial justo anterior cuenta como segundo
cuadro. Un cierre con sólo la palabra desconocida también termina la
lectura de Vosk, sin aviso ni reintento. No se habilita otra forma de
invocación en Nexa con esta prueba.

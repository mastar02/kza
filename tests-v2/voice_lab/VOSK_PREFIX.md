# VK658 · ¿Puede Vosk avisar antes del final de una frase?

## Protocolo previo del 22 de diciembre de 2026 UTC

El modelo español pequeño 0.42 instalado devuelve el identificador
ausente para «nexa» y «Nexa». Ambas filas Vosk de la prueba original
tuvieron cero nombres iniciales. Incluir una palabra fuera del diccionario
en una lista de frases no garantiza que se la pueda reconocer.

El ensayo separa un aviso acústico de la lectura del pedido. No se propone
aceptar otra palabra como invocación. No hay permisos, acciones, cambios
de umbral en la casa ni envío de audio. Todo el material es sintético.

Probar una gramática fija con `[unk]`, los términos domésticos originales,
rivales y piezas del diccionario de Vosk. En el brazo estricto sólo cuentan
las dos secuencias iniciales `ne exa` y `n exa`. El brazo amplio permite
también los comienzos `anexa` y `mexa` para comprobar el efecto de confundir
palabras cercanas. Exigir dos cuadros consecutivos que conserven el mismo
comienzo. El aviso corresponde al segundo. Cerrar al primer segmento
terminado no vacío del reconocedor o al aviso, lo que ocurra primero.
No consultar la transcripción forzada al agotar la onda. No hay un inicio
de voz conocido por el detector ni retroceso a otro segmento.

Comparar en CPU, un hilo y cuadros completos de 80 ms de la onda original,
con P12 de doce cuadros y umbral 0,90 y con el primer aviso entre ambos
lectores. Para cada modalidad recorrer BA1 (1.204 ondas), HF2 (512) y
WN4-V2 (384) en ambos sentidos. Usar un decodificador nuevo por onda.
Conservar los tiempos de creación y avance, el uso de CPU y la memoria.
El p99 de avance debe quedar por debajo de 80 ms. Los tiempos del lector
no incluyen la ejecución posterior de una orden.

Reutilizar las ventanas, grupos y vetos de [WK269](SEGMENTAL_NAME.md).
En su estructura de resultados la clave `segmental` identifica aquí a Vosk.
Conservar los controles sin nombre, menciones, homófonos y pedidos con
apagado por separado. Informar el cambio por onda contra P12, sus avances
indebidos y pérdidas, además de los totales. Basta un veto en un banco,
una diferencia de decisiones entre pasadas o una pérdida de plazo para
descartar la modalidad. Los bancos ya se conocen y se superponen.
Una unión que cruza a tiempo no acredita una orden ni un permiso.

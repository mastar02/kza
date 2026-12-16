# OF6-C · Corrección del conteo de intervalos

El 16 de diciembre de 2026 la primera ejecución de `9075e7e5` rechazó el
archivo original en `of6c_count` antes de abrir ningún candidato. La
previsión de 36 intervalos en el protocolo `85e12094` era incorrecta. El
informe OF6 con el SHA-256 ya fijado `980f955c…` declara **39 intervalos
únicos para 84 posiciones de 12 señales**. El recuento por señal y límites
da 27 intervalos nativos y 12 referencias, sin intersección. Hay tres
intervalos nativos distintos para cada una de las señales `tune-0-000-0`,
`tune-0-001-0` y `tune-0-056-0`, y dos para cada una de las otras nueve.

Se exigen los 39 tanto al reproducir el informe Turbo como al generar la
lista para los dos recorridos del motor. Cada columna contiene 39 filas.
El campo `analysis.coverage` desglosa las 72 entregas nativas y 12 referencias,
los intervalos únicos de cada población, la intersección, los exclusivos y
la unión. La identidad sigue incluyendo la señal, los límites y la huella
de PCM. Se rechaza una intersección inesperada aunque se conserve el
total. Los brazos nativos que coinciden sólo comparten el cálculo y conservan
sus posiciones para las métricas respectivas.

Se mantienen el protocolo original sellado, las entradas, la CLI, los dos
órdenes y todos los criterios de comparación. El doble de 39 intervalos
reprodujo el rechazo antes de la corrección. Ahora se exige que pase
y que siga rechazándose una entrada de 36.

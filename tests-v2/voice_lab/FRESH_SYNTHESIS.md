# VD86-N · Síntesis local y comparación de réplicas

Protocolo del 20 de diciembre de 2026 UTC, anterior a la generación.
La matriz [VD86-T](FRESH_MATRIX.md) fija 384 posiciones y semillas. No
se usa una voz humana como referencia. La instrucción de voz, el acento
y la pausa solicitados no constituyen una medición de su realización.

## Hipótesis

Conservar dos generaciones completas del mismo diseño, en sentidos
opuestos. Comprobar si variar el orden de síntesis afecta las muestras,
el término de la generación y las posiciones utilizables. Reutilizar
los pesos, entorno, límites y procedimiento CPU de VD54. Conservar la
primera generación como entrada primaria. La segunda sirve para medir
reproducibilidad. No reemplazar silencios ni truncamientos por la segunda.
Rechazar una entrada no vinculada a su receta y sus bytes. Abortar la
comparación de mezclas pareadas si las generaciones no coinciden.

## Criterios para el banco posterior

Para cada posición producir, en el mismo orden, cerca, lejos, lejos con
otra voz y lejos con música. Para la interferencia hablada usar siempre
el índice 63 de la otra voz de la pareja dentro de la misma partición.
Las parejas son v0/v1, v2/v3 y v4/v5. Conservar los fallos del fondo
como ausencias de ese perfil. Ningún fondo se elige por su transcripción.
Sólo la voz principal lleva la referencia que se busca reconocer.

En cada perfil separar los 192 pedidos de los 192 controles. Mantener
aparte las doce referencias, las variantes, los fragmentos y el eco.
Los mismos textos y señales se usan más de una vez. No contar
repeticiones como usuarios independientes. Una coincidencia por texto
o por detector no prueba una acción. Una frase diferente de la escrita
puede deberse al sintetizador. No promover un motor con este banco.

## Reproducción

Usar la cuenta de desarrollo y una ruta privada externa al checkout.
Desde el entorno CPU cerrado de VD54, en procesos separados, pasar a
`fresh_synthesis` el directorio local y `--order forward` o
`--order reverse`. Registrar el SHA-256 devuelto para cada uno.
Verificar sin volver a sintetizar mediante `--verify` y el mismo
sello externo, en el mismo sentido. Invocar `paired(root, first,
second)` con ambos sellos antes de procesar las señales. La carpeta
y los índices no se incluyen en el repositorio.

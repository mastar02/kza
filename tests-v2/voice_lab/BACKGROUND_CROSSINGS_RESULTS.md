# HC1067 · Dónde se pierden las primeras entregas en BA1

El 23 de diciembre de 2026 se aplicó el [protocolo de cruces](BACKGROUND_CROSSINGS.md)
en Linux sobre el banco sintético ya expuesto. De 222 pedidos, la configuración
normal publicó 132. En 84 de los 90 que faltan ninguno de los dos detectores evaluados
alcanzó su umbral en toda la onda. En los otros seis sólo lo alcanzó el
banco secundario. Un pico del banco por sí solo no garantiza que la señal
sea apta para verificar el nombre.
Cualquier cambio que conserve esos umbrales como condición necesaria y las
mismas salidas acústicas seguirá sin alcanzar esos 84 pedidos.

## Cobertura de la prueba dirigida

La [prueba en Rust](../../crates/nexa-audiod/tests/room_pipeline/onset_debt/paired.rs)
de HC1065 (`eaef8f9eb9ada0826ce0a7c0a659968e010afe45`) compara 288 pares
con puntajes programados. HC1070 (`0ef181521079062472d00f3b54a308b5511d9c33`)
añade la variante con historia previa. Para reproducir cualquiera de esas
secuencias hacen falta al menos dos cruces primarios separados por 31 a 48
cuadros de 80 ms, inclusive. Se buscaron sin aplicar los descartes posteriores.

Las 1.204 ondas, con 156.963 cuadros en total, tenían al menos 51 cuadros.
Todas cumplían los mínimos de longitud de 32 para la pareja y 51 para observar
el inicio con margen. Hubo 190 con dos o más cruces primarios, **ninguna con la
separación buscada**. Por eso tanto el criterio estricto como su variante
sensible al último cuadro dan cero. No hay casos para estimar la pérdida
condicional a esa pareja. Tampoco hubo marcas `no_speech` en estos registros.
La prueba dirigida sigue mostrando un fallo posible. Quedan sin medir otras
distancias, la continuidad entre ondas, la interacción de varias habitaciones
y el habla doméstica.

## Primera entrega por onda

Cada celda muestra entregas sobre ondas de esa clase. Los cruces se computan
a precisión nativa en toda la onda, con umbrales de 0,40 para el primario y
0,55 para el banco. Cada cuadro que alcanza o supera el umbral cuenta como
un cruce. Dos cuadros contiguos de un único pico alcanzan para entrar en el
grupo de 190. Tampoco se exige simultaneidad entre detectores. El cruce
puede ser posterior al inicio de la captura, por lo que esta tabla no atribuye
la apertura a un detector. F02 y F04 son subconjuntos de pedidos, según
[el recorrido funcional](FUNCTION_JOURNEY.md).

| Grupo | Sin cruce | Sólo primario | Sólo banco | Ambos | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pedidos | 0/84 | 11/11 | 35/41 | 86/86 | 132/222 |
| F02, apagar luz | 0/8 | 2/2 | 3/5 | 13/13 | 18/28 |
| F04, apagar escritorio | 0/6 | 2/2 | 2/3 | 9/9 | 13/20 |
| Controles | 0/772 | 22/22 | 30/60 | 128/128 | 180/982 |

| Partición | Grupo | Ondas | Entregas | Dos o más cruces primarios | Sin cruce | Sólo banco sin entrega |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tune | Pedidos | 102 | 62 | 18 | 40 | 0 |
| tune | Controles | 246 | 11 | 9 | 234 | 1 |
| guard | Controles | 576 | 120 | 72 | 434 | 22 |
| holdout | Pedidos | 120 | 70 | 54 | 44 | 6 |
| holdout | Controles | 160 | 49 | 37 | 104 | 7 |

`guard` contiene sólo controles. En `holdout` faltan 6 de 16 F02 y 2 de 8 F04.
Todas las particiones habían intervenido en análisis anteriores. Esta lectura
exploratoria no estima el rendimiento en voces nuevas, la precisión de intención
ni la frecuencia de acciones accidentales. No habilita bajar umbrales ni
publicar una versión.

## Reproducción local

Se usó la revisión `2b10b41cdbcbaa8f91f403da4d091c9ca9ad4b3f` y ONNX
Runtime 1.24.3. En el entorno de laboratorio de KZA, con `tests-v2/voice_lab`
en `PYTHONPATH`, pasar por argumento la raíz absoluta de los insumos sellados
de CM1019. El cálculo de HC1067 lee los puntajes existentes. El contraste de
historia de CM1019 se ejecuta aparte y requiere los modelos locales.

```python
import sys
from pathlib import Path

import background_crossings
from hybrid_run import encode, sha

root = Path(sys.argv[1])
receipt = background_crossings.evaluate(root)
assert receipt["reverse_equal"] and receipt["synthetic_only"]
print(sha(encode(receipt)))
```

Ambos recorridos generan la misma huella de observaciones por onda. Se vuelve
a abrir el banco al final. El cambio de orden comprueba repetibilidad, sin
crear una segunda muestra. La ejecución `rc1067cross1` pasó 56 pruebas
dirigidas. La evaluación de ambos órdenes tomó 98,60 s con un máximo de
718.420 KiB de memoria residente. Son costos de análisis del banco completo.

| Objeto | SHA-256 |
| --- | --- |
| Protocolo | `169cdafdbe03245f38ef32424357de2a61cbb9958c2194c503a5b40793d49dee` |
| background_crossings.py | `343595dea978ce1704901f73481b173fb2e26cd0a5ebbb3238553e8f290f7b4e` |
| Banco | `d35d5cb6a74db129e6ed7aa3792d28dc5d41dd35d99e12e34694a19055b6abb9` |
| Observaciones | `2d1b1da59853b80a3039b8d4962e2eed4213e34e465b95990fa0114b1ee33d42` |
| Recibo HC1067 | `735ee41c46a108e4e09eb5003a34cfabd7dc2d48b9d1ec96f4ac86aa47900c96` |
| Recibo de control CM1019, `background_history.evaluate(root)` en `dea20c89d` | `2c3987cea0222c1366649038a26b60644580ce38948a873a92d21f2f86059877` |

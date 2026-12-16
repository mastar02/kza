# OF6-C · Lecturas independientes de una continuación de luz

Protocolo de laboratorio propuesto el 16 de diciembre de 2026 sobre
`cb2a6f82`, fijado antes de ejecutar los tres candidatos. OF6 y OF6-B
ya fueron observados. Se investiga si cambiar el reconocimiento del mismo
recorte conserva el nombre inicial, el verbo y la negación, y cambia la
frase completa. Las voces de validación proceden de ajuste de otros
ensayos. No se abre otra reserva, entrena, decide por votación, modifica
Brain ni se concede ninguna autorización.

## Entradas cerradas

- Productor `eb2c03247752a866c29fcf1b2f8cff83a7533b75`,
  `of6-native-rc42of6p2.jsonl`, SHA-256
  `ae69d024bb9693a8dbd3ce85b82b55c2024290019ad0bf3c036da8fc755f405e`.
- Lector `a5e3fc05cdebc1680f5631cfdfdb130efa789fc2`,
  `of6-reads-rc43of6r1/report.json`, SHA-256
  `980f955c70eac588dd4087f70e7d56d492e99c18a53a048daf6f17f19b0c14ef`.
  Exigir revisión original, mismas fuentes del lector y contrato de
  paquetes, huellas de pesos, identidad de cada WAV y recorte, lectura
  de las siete columnas y reproducción del informe por el contrato OF6.
  Mantener separada la revisión de este comparador.
- SM1R, `rc37sm1rerun1/output.pins`, SHA-256
  `536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368`.
  Reutilizar los pesos, adaptadores, tokens y compilaciones registrados
  en SM1 y verificados en SV1. Tres motores y dos familias adicionales.
  Cohere Transcribe Nano int8 (`nano`, módulo corregido `a6201488`) y
  Cohere Transcribe de 14 idiomas int8 (`cohere`, `b8291d8e`) comparten
  familia. NeMo Canary 180M Flash int8 (`canary`, `b8291d8e`) es la otra.
  Sherpa 2.0.4, español, CPU, dos hilos, greedy, mismos adaptadores SM1.
  No sustituir una compilación por otra con igual versión pública.

## Comparación pareada

1. Conservar 12 ondas de `tune`, voces 0 y 1 para exploración y voz 2
   para validación interna. En cada una, 6 entregas nativas de tipo 3
   en orden OF6 (acelerada y temporizada, 160, 560 y 1120 ms). Medir
   además la referencia íntegra de OF6 como diagnóstico aparte, sin
   mezclarla con las 72 entregas. No inspeccionar otros grupos.
2. Reconstruir PCM mono f32le a 16 kHz desde cada WAV sellado en
   [inicio, fin). Identidad por ID, WAV, límites y huella de PCM. Por
   onda recorrer referencia y luego los seis brazos. Compartir el cálculo
   sólo en intervalos idénticos. Las 84 posiciones corresponden a 36
   intervalos únicos. Hacer una pasada por orden de primera aparición y
   otra exactamente inversa. Por pasada abrir un motor nuevo y calentarlo
   con uno y tres segundos de ceros. Cada recorte usa un flujo propio
   sin relleno, VAD, vocabulario ni pistas añadidas. Nunca entregar al
   motor identidad, etiqueta, brazo, texto de referencia o hipótesis previa.
3. Conservar la primera pasada para el análisis frente a las dos lecturas
   Turbo ya selladas, sin relleno y con 320 ms de ceros antepuestos. La
   réplica comprueba dependencia del orden. Registrar cualquier discrepancia
   de cadena y de palabras. Sin sustituciones ni elección entre resultados.
   Registrar vacíos, tiempos por inferencia única, carga, máximo de memoria
   del proceso y advertencias de fin de secuencia. Un fallo del backend o
   de integridad impide publicar. Una respuesta vacía sin error es un dato.
4. Normalizar con `measure.words` y reutilizar los criterios léxicos OF6.
   Comparar por separado la exactitud, «Nexa» como primera palabra y verbo
   de los pedidos con nombre, aciertos de apagado local, inserción de
   «Nexa» en el apagado sin nombre y conservación de «no» en la negación.
   El apagado sin nombre puede ser un pedido en contexto. Medir por separado
   una lectura de la negación sin «no» y sin texto, y una sin «no» con
   verbo de acción. Separar ganancias y pérdidas por posición frente a
   cada lectura de Turbo. Informar posiciones, intervalos únicos y referencia,
   por grupo y desgloses por pausa/reloj y fórmula.
5. Una pérdida de nombre, verbo o exactitud en pedidos, pérdida de la
   negación, inserción nueva del nombre donde no se dijo, discrepancia de
   orden o falta de ganancia de frases exactas en ambos grupos frente a
   cualquiera de las dos lecturas impide justificar otra evaluación como
   sustituto. El ensayo es exploratorio incluso si ningún bloqueo aparece.
   Las comparaciones por posición reutilizan audio y las dos lecturas
   Turbo comparten modelo. No son observaciones independientes. Se compara
   el procesamiento completo de cada adaptador sin aislar arquitectura,
   cuantización, normalización interna ni hardware. No inferir impacto
   real de latencia, ejecución, permisos ni control de vivienda.

## CLI y lectura del informe

Ejecutar en un checkout limpio del comparador con ambos commits históricos
presentes en Git. Usar el entorno local de SM1 y EA13. La ruta absoluta
`$L` apunta al directorio externo del laboratorio. Correr cada motor en
un proceso separado, de forma secuencial.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=''
p=tests-v2/voice_lab/followup_aux.py
for engine in nano cohere canary
do
    out="$L/of6-aux-$engine-rc43of6c1"
    (
        unset PYTHONPATH
        if test "$engine" = nano
        then
            export PYTHONPATH="$L/asr37-native/runtime"
        fi
        seal=$(nice -n 10 python -B "$p" "$L" "$out" --engine "$engine")
        printf '%s %s\n' "$engine" "$seal"
        python -B "$p" "$L" "$out" --engine "$engine" --verify "$seal"
    )
done
```

`--verify` recibe el SHA-256 externo de `report.json`. Comprueba también los
pesos de Turbo y del candidato, el entorno archivado y las dependencias de
OF6 sin importar Sherpa ni ejecutar inferencia. `load_verified(root, out,
name, seal)` devuelve las dos columnas de bytes por orden y el informe.
El programa contrasta los archivos preexistentes del laboratorio contra
la revisión del lector, salvo la prueba `test_followup_audio.py`. Comprueba
el Git original de OF6 y reproduce su informe con las mismas fuentes.
También exige el mismo árbol de audiod y productor de prueba que OF6.
Conservar el checkout del comparador para toda verificación posterior.

Cada columna `forward.jsonl` y `reverse.jsonl` contiene sólo los 36
intervalos sintéticos con su identidad, texto y tiempos. El informe incluye
`analysis.slots` para localizar cada posición por índice `interval` dentro de
`analysis.interval_metrics`. En `analysis.groups`, `delivered` pondera las seis
posiciones de entrega, `distinct` las desduplica y `reference` separa los
originales. Los contadores `added` y `removed` comparan con cada lectura
Turbo. En `risk`, un aumento representa exposición. `request_exact` incluye
el apagado sin nombre en contexto, `named_request_exact` sólo los pedidos
con vocativo. `no_missing_action` usa exclusivamente la lista de verbos
de encendido y apagado de `followup_aux_score.ACTIONS`. No interpreta
sinónimos, destinatarios, causas de error ni intención. `analysis.blockers`
enumera los criterios que desaconsejan seguir con el candidato.

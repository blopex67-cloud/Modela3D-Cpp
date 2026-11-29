# Modela3D Lua

Editor 3D móvil hecho en Lua con Defold. Prototipo inicial de modelado por primitivas: cubo, esfera y cilindro en vista alámbrica; órbita táctil; selección; mover, girar y escalar por ejes; guardado local de escena.

## APK Android

El workflow de GitHub Actions compila un APK debug arm64 al actualizar `main`. Se publica como asset de la versión `apk-latest`.

## Alcance actual

Es un primer MVP de editor alámbrico: todavía no importa/exporta formatos 3D, no edita vértices individuales y no se ha validado en un teléfono físico. La escena se guarda en el almacenamiento local de la app.

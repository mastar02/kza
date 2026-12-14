import { test, expect, login, expectStatus } from './fixtures'

const path = '/api/admin/command-review'

test('La revisión pide consentimiento y el operador puede pausarla para visitas desde Casa', async ({ page }) => {
  await login(page, 'OPERATOR')
  const panel = page.getByRole('group', { name: 'Revisión local de pedidos' })
  await page.getByRole('button', { name: 'Acceso y sistema' }).click()
  const enable = panel.getByRole('button', { name: 'Activar revisión' })
  const pause = panel.getByRole('button', { name: 'Pausar y borrar audios' })
  await expect(enable).toBeVisible()
  await expect(panel).toContainText('sala explícita y confirmación de Home Assistant')
  page.once('dialog', dialog => dialog.dismiss())
  await enable.click()
  await expect(panel).toContainText('Revisión en pausa')
  page.once('dialog', async dialog => {
    expect(dialog.message()).toContain('24 horas')
    expect(dialog.message()).toContain('consulta de estado')
    expect(dialog.message()).toContain('sala explícita')
    expect(dialog.message()).toContain('Next up')
    await dialog.accept()
  })
  await enable.click()
  await expect(panel).toContainText('Revisión local activa')
  await expect(panel).toContainText('Pedidos guardados')
  await expect(panel).toContainText('0 por inicio sin verificar y 0 por posible audio anterior al permiso')
  await page.route('**' + path, async route => {
    const response = await route.fetch()
    const json = { ...await response.json(), skipped_unverified: 3, skipped_boundary: 2 }
    await route.fulfill({ response, json })
  })
  await panel.getByRole('button', { name: 'Actualizar revisión' }).click()
  await expect(panel).toContainText('3 por inicio sin verificar y 2 por posible audio anterior al permiso')
  await page.unroute('**' + path)
  await page.getByRole('button', { name: 'Casa', exact: true }).click()
  await expect(pause).toBeVisible()
  await pause.click()
  await expect(panel).toContainText('Se borraron los audios de revisión')
  await expect(panel).not.toContainText('por inicio sin verificar')
  await expect(panel).toContainText('Revisión en pausa')
  await page.reload()
  await expect(panel).toContainText('Revisión en pausa')
  await expect(enable).toHaveCount(0)
})

test('Las cuentas de casa no pueden activar la revisión ni consultar sus contadores', async ({ page }) => {
  await login(page, 'HOME')
  await expectStatus(page, path, 403)
  await expect(page.getByRole('group', { name: 'Revisión local de pedidos' })).toHaveCount(0)
})

test('La pausa sigue disponible si falla la consulta y no anuncia un borrado sin confirmar', async ({ page }) => {
  await page.route('**' + path, route => route.fulfill({ status: 503, json: { error: 'unavailable' } }))
  await login(page, 'OPERATOR')
  const panel = page.getByRole('group', { name: 'Revisión local de pedidos' })
  await expect(panel).toContainText('Revisión sin verificar')
  const sent = page.waitForRequest(r => r.url().endsWith(path) && r.method() === 'POST')
  await panel.getByRole('button', { name: 'Pausar y borrar audios' }).click()
  expect((await sent).postDataJSON()).toEqual({ enabled: false })
  await expect(panel.getByRole('alert').first()).toBeVisible()
  await expect(panel).not.toContainText('Se borraron')
})


test('Un fallo al guardar la pausa permite repetirla sin ofrecer reactivación', async ({ page }) => {
  let failed = true
  await page.route('**' + path, route => {
    if (route.request().method() === 'POST') {
      expect(route.request().postDataJSON()).toEqual({ enabled: false })
      failed = false
    }
    return route.fulfill({ json: {
      enabled: false, revision: 'abc', retained: 0, rooms: 4, max_hours: 24, persistence_failed: failed,
    } })
  })
  await login(page, 'OPERATOR')
  await page.getByRole('button', { name: 'Acceso y sistema' }).click()
  const panel = page.getByRole('group', { name: 'Revisión local de pedidos' })
  const enable = panel.getByRole('button', { name: 'Activar revisión' })
  await expect(panel.getByRole('alert')).toContainText('Volvé a pausar')
  await expect(enable).toHaveCount(0)
  await expect(panel).toContainText('Pausa sin guardar')
  await panel.getByRole('button', { name: 'Pausar y borrar audios' }).click()
  await expect(panel).toContainText('Revisión en pausa')
  await expect(enable).toBeVisible()
})

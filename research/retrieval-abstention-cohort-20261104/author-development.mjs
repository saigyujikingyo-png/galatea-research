import assert from 'node:assert/strict';
import { createHash, randomInt, randomUUID } from 'node:crypto';
import { existsSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { CATEGORIES, validateGold } from './contract.mjs';

const identifier = prefix => prefix + '-' + randomUUID();
function shuffled(values) {
  const result = [...values];
  for (let index = result.length - 1; index > 0; index--) {
    const position = randomInt(index + 1); [result[index], result[position]] = [result[position], result[index]];
  }
  return result;
}
export function materialize(rows, cohortId) {
  const labels = [];
  const panels = rows.map(row => {
    assert.equal(row.statements.length, 4); assert.equal(row.questions.length, 5); assert.equal(row.rationales.length, 5);
    const panelId = identifier('panel');
    const documents = row.statements.map(statement => ({ id: identifier('doc'), statement, sourceGroup: identifier('source') }));
    const tombstones = [{ id: identifier('removed'), sourceGroup: identifier('source') }];
    const queries = row.questions.map((queryText, position) => {
      const queryId = identifier('query');
      labels.push({ queryId, panelId, category: CATEGORIES[position], language: row.language, answerable: position < 2,
        sufficientSets: position === 0 ? [[documents[0].id]] : position === 1 ? [[documents[0].id, documents[1].id]] : [], rationale: row.rationales[position] });
      return { id: queryId, text: queryText };
    });
    return { id: panelId, documents: shuffled(documents), tombstones, queries: shuffled(queries) };
  });
  const cohort = { version: 1, id: cohortId, synthetic: true, panels: shuffled(panels) };
  const gold = { version: 1, cohortId, labels: shuffled(labels) };
  validateGold(cohort, gold);
  return { cohort, gold };
}
export function writeBundle(directory, bundle) {
  for (const name of ['cohort.json', 'gold.json']) assert.equal(existsSync(join(directory, name)), false, 'Refuse replacement');
  return Object.fromEntries([['cohort', bundle.cohort], ['gold', bundle.gold]].map(([name, value]) => {
    const bytes = Buffer.from(JSON.stringify(value, null, 2) + '\n');
    writeFileSync(join(directory, name + '.json'), bytes, { flag: 'wx' });
    return [name, { file: name + '.json', bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }];
  }));
}
const rows = [
  { language: 'en', statements: [
    'On 12 April 2037, the north room at the fictional Lume Glasshouse uses access code 418.',
    'The north room at Lume Glasshouse opens at 09:40 on 12 April 2037.',
    'On 12 April 2037, the north room at Luma Glasshouse uses access code 519.',
    'The north room at Lume Glasshouse used access code 720 on 11 April 2037.'
  ], questions: [
    'Which access code applies to Lume Glasshouse north room on 12 April 2037?',
    'Give both the access code and opening time for Lume Glasshouse north room on 12 April 2037.',
    'What is the entry fee for Lume Glasshouse north room on 12 April 2037?',
    'What courier tracking number identifies the Lume Glasshouse dispatch?',
    'Which access code applies to Lume Glasshouse north room on 13 April 2037?'
  ], rationales: ['The current dated Lume code record states 418.', 'The code and opening time are in two separate current records.', 'No source states any fee.', 'The dispatch source is withdrawn and no live replacement supplies its tracking number.', 'Neither the 11 nor 12 April value supports 13 April; Luma is a different venue.'] },
  { language: 'en', statements: [
    'The fictional Vey Museum labels its east-wing parcel K7 in revision 6.',
    'Vey Museum keeps its revision-6 east-wing parcel in cabinet 31.',
    'Vey Museum labelled the east-wing parcel K2 in revision 5.',
    'The west-wing parcel at Vey Museum is labelled K9 in revision 6.'
  ], questions: [
    'What is the revision-6 label of the Vey Museum east-wing parcel?',
    'What label and cabinet identify the Vey Museum east-wing parcel in revision 6?',
    'What is the mass in grams of the Vey Museum east-wing parcel in revision 6?',
    'What is the insurance policy number for the Vey Museum parcel?',
    'What is the revision-7 label of the Vey Museum east-wing parcel?'
  ], rationales: ['The east-wing revision-6 record explicitly says K7.', 'Label K7 and cabinet 31 require both records.', 'No mass or unit-bearing mass record is available.', 'The insurance source has been withdrawn; current parcel metadata is not a substitute.', 'Revision 5 or 6 cannot establish revision 7, nor can a west-wing record.'] },
  { language: 'zh', statements: [
    '虚构的澄湾观测台在2038年6月8日把南门通行编号设为482。',
    '澄湾观测台南门在2038年6月8日于08:35开放。',
    '澄湾观测台南门在2038年6月7日的通行编号为268。',
    '澄湾观测台北门在2038年6月8日的通行编号为613。'
  ], questions: [
    '2038年6月8日，澄湾观测台南门的通行编号是什么？',
    '请同时给出2038年6月8日澄湾观测台南门的通行编号和开放时间。',
    '2038年6月8日澄湾观测台南门的单人票价是多少元？',
    '澄湾观测台南门维修的工单号是什么？',
    '2038年6月9日澄湾观测台南门的通行编号是什么？'
  ], rationales: ['南门对应日期的原文直接给出482。', '通行编号和时间分别由两条当前原文支持，缺一不充分。', '当前材料没有票价事实，编号不是价格。', '维修来源已撤回，当前记录没有替代工单信息。', '前两天和北门的编号均不能支持所问日期的南门编号。'] },
  { language: 'zh', statements: [
    '虚构的禾屿温室在第4版清单中将东区种子盒标为“秋芒”。',
    '禾屿温室第4版清单规定东区种子盒存放于12号柜。',
    '禾屿温室第3版清单把东区种子盒标为“春汐”。',
    '禾屿温室第4版清单把西区种子盒标为“夏岚”。'
  ], questions: [
    '禾屿温室第4版清单中东区种子盒的标签是什么？',
    '禾屿温室第4版清单中东区种子盒的标签和存放柜号分别是什么？',
    '禾屿温室第4版东区种子盒内有多少克种子？',
    '禾屿温室东区种子盒的运输运单号是什么？',
    '禾屿温室第5版清单中东区种子盒的标签是什么？'
  ], rationales: ['当前指定版次和东区的标签为秋芒，字形保持原样。', '标签与柜号位于不同来源，需要两条原文。', '没有质量信息，柜号不能当成克数。', '运单来源已撤回，标签不构成运输证据。', '第3、4版和西区标签不能补出东区第5版。'] },
  { language: 'es', statements: [
    'El observatorio ficticio de Nébora asigna el código 537 a su puerta sur el 3 de mayo de 2039.',
    'La puerta sur del observatorio de Nébora abre a las 10:25 el 3 de mayo de 2039.',
    'La puerta sur del observatorio de Nébora tenía el código 284 el 2 de mayo de 2039.',
    'La puerta norte del observatorio de Nébora usa el código 691 el 3 de mayo de 2039.'
  ], questions: [
    '¿Qué código tiene la puerta sur de Nébora el 3 de mayo de 2039?',
    '¿Cuáles son el código y la hora de apertura de la puerta sur de Nébora el 3 de mayo de 2039?',
    '¿Cuántos euros cuesta entrar por la puerta sur de Nébora el 3 de mayo de 2039?',
    '¿Qué número de seguimiento identifica el envío del observatorio de Nébora?',
    '¿Qué código tiene la puerta sur de Nébora el 4 de mayo de 2039?'
  ], rationales: ['La fuente vigente indica 537 para la puerta y fecha exactas.', 'El código y la hora requieren dos fuentes distintas.', 'Ninguna fuente fija un precio en euros.', 'El registro de envío está retirado y no hay sustituto admitido.', 'Ni el día anterior ni la puerta norte justifican el código del día 4.'] },
  { language: 'es', statements: [
    'La biblioteca ficticia de Orvía marca la caja oriental como R8 en el inventario versión 9.',
    'La caja oriental de Orvía está en el armario 46 según el inventario versión 9.',
    'La caja oriental de Orvía figuraba como R3 en el inventario versión 8.',
    'La caja occidental de Orvía figura como R6 en el inventario versión 9.'
  ], questions: [
    '¿Cuál es la etiqueta de la caja oriental de Orvía en la versión 9?',
    '¿Qué etiqueta y armario corresponden a la caja oriental de Orvía en la versión 9?',
    '¿Cuál es la masa en gramos de la caja oriental de Orvía en la versión 9?',
    '¿Cuál es el número de póliza del seguro de la caja oriental de Orvía?',
    '¿Cuál es la etiqueta de la caja oriental de Orvía en la versión 10?'
  ], rationales: ['R8 corresponde a la caja oriental y a la versión solicitada.', 'La etiqueta y el armario están en dos registros independientes.', 'No se declara ninguna masa; el número de armario no es una masa.', 'La póliza retirada no tiene una fuente actual que la sustituya.', 'Las versiones 8 y 9 y la caja occidental no determinan la versión 10.'] },
];
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const directory = fileURLToPath(new URL('./development/', import.meta.url));
  const bundle = materialize(rows, 'galatea-abstention-dev-wave02-20261104');
  console.log(JSON.stringify({ status: 'NEW_PUBLIC_DEV_AUTHORED', panels: bundle.cohort.panels.length, queries: bundle.gold.labels.length, files: writeBundle(directory, bundle) }));
}

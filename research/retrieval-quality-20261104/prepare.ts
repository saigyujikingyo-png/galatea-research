import { readJson,audit } from './data.ts';
import type { Cohort,GoldFile,Config } from './types.ts';
const cohort=readJson<Cohort>(new URL('./cohort.json',import.meta.url));
const gold=readJson<GoldFile>(new URL('./gold.json',import.meta.url));
const config=readJson<Config>(new URL('./config.json',import.meta.url));
const report=audit(cohort,gold,config);
console.log(JSON.stringify(report,null,2));
if(report.status!=='PASS')process.exitCode=1;
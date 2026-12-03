import type { SyntheticDocument } from '../retrieval-baseline/fixture.ts';
import type { GoldQuery } from '../retrieval-baseline/cohort.ts';

export type RecallDocument = SyntheticDocument & Readonly<{ recordedAt:number }>;
export type RecallQuery = GoldQuery & Readonly<{ question:string; currentSourceOrdinals:readonly number[] }>;
export type RecallFamily = Readonly<{ id:string; documents:readonly RecallDocument[]; queries:readonly RecallQuery[] }>;

export const RECALL_PROTOCOL = {
  version:'recall-ordering-synthetic-v1', candidateBudget:6, topK:3, asOf:200_000,
  arms:['original','recent','recentExcludingCurrent'],
  timeField:'MemoryRecord.recordedAt', tieBreak:'original candidate position',
  exclusion:'any shared event ancestor, exact id and revision', refill:false,
  metrics:['hitAt3','recallAt3','unknownNonempty','rareLiteralAt3','duplicateSourcePairs','sourcePairs'],
} as const;

export const RECALL_COHORT:readonly RecallFamily[] = [
  {id:'recency-tradeoff',documents:[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC raven beacon access code is RVN731.'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC raven beacon previous access window is dawn.'},
    {root:2,recordedAt:100_300,statement:'SYNTHETIC raven beacon routine inspection note.'},
    {root:3,recordedAt:100_400,statement:'SYNTHETIC raven beacon maintenance checklist note.'},
    {root:4,recordedAt:100_500,statement:'SYNTHETIC raven beacon current access window is dusk.'},
    {root:5,recordedAt:100_600,statement:'SYNTHETIC raven beacon travel log note.'},
  ],queries:[
    {id:'new-window',text:'raven beacon',question:'What current access window is explicitly recorded?',status:'supported',relevantOrdinals:[4],currentSourceOrdinals:[]},
    {id:'old-code',text:'raven beacon',question:'What access code is explicitly recorded?',status:'supported',relevantOrdinals:[0],exactLiteral:'RVN731',currentSourceOrdinals:[]},
  ]},
  {id:'current-source-echo',documents:[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC maple workshop storage rack is blue.'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC maple workshop inventory checklist note.'},
    {root:2,recordedAt:100_300,statement:'SYNTHETIC maple workshop old attendance note.'},
    {root:9,recordedAt:100_400,statement:'SYNTHETIC maple workshop current note asks where the rack is.'},
    {root:9,recordedAt:100_500,statement:'SYNTHETIC maple workshop current note repeats the rack question.'},
    {root:9,recordedAt:100_600,statement:'SYNTHETIC maple workshop current note asks the rack question again.'},
  ],queries:[
    {id:'rack-colour',text:'maple workshop',question:'What storage rack colour is explicitly recorded?',status:'supported',relevantOrdinals:[0],currentSourceOrdinals:[5]},
    {id:'missing-combination',text:'maple workshop',question:'What locker combination is recorded? No document supplies one.',status:'unknown',relevantOrdinals:[],currentSourceOrdinals:[5]},
  ]},
  {id:'disjoint-current-source',documents:[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC willow ferry docking sign is WFZ824.'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC willow ferry old maintenance note.'},
    {root:2,recordedAt:100_300,statement:'SYNTHETIC willow ferry inventory checklist note.'},
    {root:3,recordedAt:100_400,statement:'SYNTHETIC willow ferry departure pier is north.'},
    {root:99,recordedAt:100_500,statement:'SYNTHETIC current unrelated apricot garden note.'},
  ],queries:[
    {id:'departure-pier',text:'willow ferry',question:'Which departure pier is explicitly recorded?',status:'supported',relevantOrdinals:[3],currentSourceOrdinals:[4]},
    {id:'exact-docking-sign',text:'WFZ824',question:'Find the explicitly recorded docking sign.',status:'supported',relevantOrdinals:[0],exactLiteral:'WFZ824',currentSourceOrdinals:[4]},
  ]},
  {id:'unknown-answer-vs-no-match',documents:[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC copper kiosk display contains a paper notice.'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC copper kiosk paint is grey.'},
    {root:2,recordedAt:100_300,statement:'SYNTHETIC copper kiosk opening sign points east.'},
    {root:3,recordedAt:100_400,statement:'SYNTHETIC copper kiosk old frame is wooden.'},
  ],queries:[
    {id:'missing-keypad',text:'copper kiosk',question:'What keypad sequence is recorded? No document supplies one.',status:'unknown',relevantOrdinals:[],currentSourceOrdinals:[]},
    {id:'absent-identifier',text:'NQP693',question:'Find identifier NQP693, which is absent.',status:'unknown',relevantOrdinals:[],currentSourceOrdinals:[]},
  ]},
  {id:'candidate-budget-boundary',documents:[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC violet courier parcel label is VCX482.'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC violet courier routine note one.'},
    {root:2,recordedAt:100_300,statement:'SYNTHETIC violet courier routine note two.'},
    {root:3,recordedAt:100_400,statement:'SYNTHETIC violet courier routine note three.'},
    {root:4,recordedAt:100_500,statement:'SYNTHETIC violet courier routine note four.'},
    {root:5,recordedAt:100_600,statement:'SYNTHETIC violet courier routine note five.'},
    {root:6,recordedAt:100_700,statement:'SYNTHETIC violet courier routine note six.'},
    {root:7,recordedAt:100_800,statement:'SYNTHETIC violet courier latest destination is west depot.'},
  ],queries:[
    {id:'destination-outside-pool',text:'violet courier',question:'What latest destination is explicitly recorded?',status:'supported',relevantOrdinals:[7],currentSourceOrdinals:[]},
    {id:'old-parcel-label',text:'violet courier',question:'What parcel label is explicitly recorded?',status:'supported',relevantOrdinals:[0],exactLiteral:'VCX482',currentSourceOrdinals:[]},
  ]},
  {id:'all-candidates-current',documents:[
    {root:44,recordedAt:100_100,statement:'SYNTHETIC silver observatory current note names an oval lens.'},
    {root:44,recordedAt:100_200,statement:'SYNTHETIC silver observatory current note repeats a lens question.'},
    {root:44,recordedAt:100_300,statement:'SYNTHETIC silver observatory current note lists an inspection question.'},
    {root:44,recordedAt:100_400,statement:'SYNTHETIC silver observatory current note asks about the roof.'},
    {root:44,recordedAt:100_500,statement:'SYNTHETIC silver observatory current note asks again about the lens.'},
  ],queries:[
    {id:'excluded-relevant-source',text:'silver observatory',question:'What lens shape is recorded in the current source? Exclusion intentionally removes its only relevant document.',status:'supported',relevantOrdinals:[0],currentSourceOrdinals:[4]},
    {id:'missing-frequency',text:'silver observatory',question:'What transmitter frequency is recorded? No document supplies one.',status:'unknown',relevantOrdinals:[],currentSourceOrdinals:[4]},
  ]},
];

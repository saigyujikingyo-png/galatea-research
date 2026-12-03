/** DEV_STANDIN brain: deterministic canned policy, not a model and not her. It decides only from the rendered
 * prompt (it parses the same two messages a model would get), which shows the prompt carries what a choice
 * needs: what was heard, what is unread, what was read, what happened to her last output. */
import type { PromptMessage } from '../src/cycle-prompt.ts';

type Now = { heard?: { heard: string }[]; unread?: { item: string; device: string; progress: string }[];
  read?: { device: string; complete: boolean; stopped_by?: string }[]; ongoing?: unknown[] };
const SAY: Readonly<Record<'zh' | 'en' | 'ja', readonly string[]>> = Object.freeze({
  zh: ['你好呀。', '好呀，我们慢慢聊。今天你想先说哪一件事？', '嗯，我听着呢，你接着说。', '好的，我明白了。', '嗯嗯，我在呢。'],
  en: ['Welcome back. Take it easy, I am here.', 'Okay, take your time.'],
  ja: ['おかえり。ゆっくり話そうね。', 'うん、聞いてるよ。'],
});
const langOf = (text: string): 'zh' | 'en' | 'ja' =>
  /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text) ? 'ja' : /[\p{Script=Han}]/u.test(text) ? 'zh' : 'en';
const decision = (best: 'SPEAK' | 'ACT' | 'SILENT', payloads: Record<string, unknown> = {}) => JSON.stringify({ version: 5,
  z: { THINK: -2, RECALL: -2, SPEAK: best === 'SPEAK' ? 3 : -1, ASK: -2, ACT: best === 'ACT' ? 3 : -1, REST: -2, SILENT: best === 'SILENT' ? 1 : 0 },
  payloads });

export function createFakeBrain(): Readonly<{ complete(messages: readonly PromptMessage[]): string; calls(): number }> {
  let calls = 0, said = 0, wrote = 0;
  const say = (lang: 'zh' | 'en' | 'ja') => { const list = SAY[lang]; return list[(said++) % list.length]!; };
  return Object.freeze({
    calls: () => calls,
    complete: (messages: readonly PromptMessage[]) => {
      calls++;
      const now = (JSON.parse(messages[1]!.content) as { now: Now }).now;
      const heard = now.heard ?? [], unread = now.unread ?? [], read = now.read ?? [];
      const reading = unread.some(u => u.progress === 'reading now');
      const lastRead = read.at(-1);
      if (heard.length > 0) return decision('SPEAK', { SPEAK: { mode: 'SAY', say: say(langOf(heard.at(-1)!.heard)) } });
      if (lastRead && !lastRead.complete) return decision('SILENT'); // someone started talking to her; she waits
      if (lastRead && lastRead.device === 'mail') return decision('SPEAK', { SPEAK: { mode: 'BOTH',
        say: '我看完你的信了。周六上午去公园散步，听起来很舒服。', write: '信我读完了：周六上午公园散步、下午回来休息，我觉得这个安排挺好的。' } });
      if (lastRead) return decision('SPEAK', { SPEAK: { mode: 'WRITE', write: (wrote++) === 0
        ? '收到，我看完了。早点休息，明天早上我提醒你带伞。'
        : '我把你的消息看完了。先别急着决定，可以把两边要花的时间和要学的东西都列出来，我们晚点一起慢慢比。' } });
      if (!reading && unread.length > 0) {
        const pick = unread.find(u => u.progress === 'partly read') ?? unread.find(u => u.device === 'mail') ?? unread[0]!;
        return decision('ACT', { ACT: { action: 'READ', item: pick.item } });
      }
      return decision('SILENT');
    },
  });
}

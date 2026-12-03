/** Compile-only contract checks; included by tsconfig, never a runtime decoder. */
import type { ContactPercept } from '../src/cognitive-loop-contracts.ts';
import type { ContactChannelProfile, ReachGrade, ReachGrant } from '../src/self-model-contracts.ts';

type AcceptProfile<T extends ContactChannelProfile> = T;
type Shared = {
  channelId: string;
  // Reach remains a separate classification; this contract must not narrow it.
  defaultReach: ReachGrade;
};
type Room = Shared & {
  kind: 'room';
  senderSees: { presence: boolean; delivered: boolean; readReceipts: 'none' };
  reception: 'content_pushed';
  identity: 'perceived';
  endpointDevice: 'body_part';
  grant: null;
};
type Inbox = Shared & {
  kind: 'inbox';
  senderSees: { presence: boolean; delivered: boolean; readReceipts: 'none' | 'per_contact_opt_in' };
  reception: 'cue_pushed_content_pulled';
  identity: 'authenticated';
  endpointDevice: 'tool';
  grant: ReachGrant;
};

type BirthRoomAccepted = AcceptProfile<Room>;
type GrantedRoomAccepted = AcceptProfile<Omit<Room, 'grant'> & { grant: ReachGrant }>;
type InboxAccepted = AcceptProfile<Inbox>;
type InboxReceiptsDisabledAccepted = AcceptProfile<Inbox & { senderSees: { readReceipts: 'none' } }>;
type InboxContactOptInAccepted = AcceptProfile<Inbox & { senderSees: { readReceipts: 'per_contact_opt_in' } }>;

// @ts-expect-error Inbox content must be pulled, never pushed as room speech.
type InboxContentPushRejected = AcceptProfile<Omit<Inbox, 'reception'> & { reception: 'content_pushed' }>;
// @ts-expect-error An inbox identifies a platform-authenticated account.
type InboxPerceivedIdentityRejected = AcceptProfile<Omit<Inbox, 'identity'> & { identity: 'perceived' }>;
// @ts-expect-error An inbox endpoint is a tool, not a body part.
type InboxBodyPartRejected = AcceptProfile<Omit<Inbox, 'endpointDevice'> & { endpointDevice: 'body_part' }>;
// @ts-expect-error The birth-room null grant does not apply to an inbox.
type InboxNullGrantRejected = AcceptProfile<Omit<Inbox, 'grant'> & { grant: null }>;
// @ts-expect-error A room pushes speech rather than only an inbox cue.
type RoomCueOnlyRejected = AcceptProfile<Omit<Room, 'reception'> & { reception: 'cue_pushed_content_pulled' }>;
// @ts-expect-error Room identity is perceived and is not platform authentication.
type RoomAuthenticatedIdentityRejected = AcceptProfile<Omit<Room, 'identity'> & { identity: 'authenticated' }>;
// @ts-expect-error The room listener is a body part, not the visitor's tool.
type RoomToolEndpointRejected = AcceptProfile<Omit<Room, 'endpointDevice'> & { endpointDevice: 'tool' }>;
// @ts-expect-error A room has no read-receipt concept, including per-contact opt-in.
type RoomReadReceiptsRejected = AcceptProfile<Omit<Room, 'senderSees'> & { senderSees: Inbox['senderSees'] }>;

// Structural typing still accepts an existing object with extra body text.
// This positive check records the gap; only a future runtime boundary can close it.
type InboxCue = Extract<ContactPercept, { kind: 'inbox_cue' }>;
type AcceptCue<T extends InboxCue> = T;
type UpstreamCueWithBody = InboxCue & { text: string };
type ExtraTextRemainsStructurallyAssignable = AcceptCue<UpstreamCueWithBody>;

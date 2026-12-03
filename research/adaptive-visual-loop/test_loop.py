"""Synthetic mechanism tests. No camera, microphone, playback or model download."""
import copy
from dataclasses import replace
import unittest
import numpy as np
import torch
from loop import (Stamp, GrayFrame, Detection, align_detection, ObjectState, Evidence,
    ObjectView, DetailResult, DetailBudget, AdaptiveLoop, make_local_view, local_view_key, match_boxes)
from policy import (CausalValues, FocusPolicy, action_grid, value_loss, FEATURES)
from experiment import (ExactReplay, MissingCrop, FrameRecord, Truth, evaluate,
    counterfactual_rollout, temporal_targets, train_sequences, observation_error, RTDetrConsumer, COCO_TO_CLASS, transformed_records,
    collect_training_examples, mask_training_arm, run_visual_schedule, TaskInputs)


def stamp(seq=0,t=0.,**changes):
    return replace(Stamp("body","session","synthetic","epoch",seq,t,"monotonic",64,64),**changes)


BOX = (20/64,16/64,12/64,12/64)


def pixels(dx=0,category=0,blank=False):
    gray = np.zeros((64,64),np.uint8)
    if not blank:
        patch = np.random.default_rng(17).integers(70,220,(12,12),dtype=np.uint8)
        gray[16:28,20+dx:32+dx] = patch
    rgb = np.zeros((64,64,3),np.uint8)
    rgb[:,:,category] = gray
    return gray,rgb


def frame(seq=0,t=0.,dx=0,category=0,blank=False):
    gray,rgb = pixels(dx,category,blank)
    return GrayFrame(stamp(seq,t),gray),rgb


def seed_scene():
    f,rgb = frame()
    scene = ObjectState()
    d = Detection(BOX,0,.9,f.stamp)
    scene.advance(f,(align_detection(f,f,d),))
    return scene,f,rgb


class ColorConsumer:
    """Recognizes procedural colors by reading actual crop pixels, never the test labels."""
    def __init__(self,latency=0.):
        self.latency=latency
        self.calls=0
    def __call__(self,view):
        self.calls+=1
        y,x = np.where(view.rgb.max(2)>0)
        detections = ()
        if len(x):
            h,w = view.rgb.shape[:2]
            box=(x.min()/w,y.min()/h,(x.max()-x.min()+1)/w,(y.max()-y.min()+1)/h)
            category = int(view.rgb.sum((0,1)).argmax())
            detections=((box,category,.99),)
        return DetailResult(view,detections,view.parent_stamp.t+self.latency)


class RecordingPolicy:
    def __init__(self,once=True):
        self.seen=[]
        self.once=once
    def begin_domain(self,stamp):
        self.seen=[]
    def step(self,views,stamp,relevance,features,budget,detail_busy=False):
        self.seen.append(tuple(views))
        if detail_busy or (self.once and len(self.seen)>1):
            return None
        return dict(roi=(0.,0.,1.,1.),object_id=None)


def records():
    rows=[]
    for i in range(11):
        f,rgb=frame(i,i/10,category=0 if i<2 else 2)
        rows.append(FrameRecord(f,rgb,(Truth(BOX,0 if i<2 else 2),)))
    return rows


class AlignmentTests(unittest.TestCase):
    def test_measured_translation_preserves_category_time(self):
        scene,a,_=seed_scene()
        b,_=frame(1,.1,dx=5)
        v=scene.advance(b)[0]
        self.assertEqual(v.position.stamp,b.stamp)
        self.assertEqual(v.category.stamp,a.stamp)
        np.testing.assert_allclose(v.position.value,(25/64,16/64,12/64,12/64))

    def test_capture_domains_and_time_cannot_be_rebound(self):
        a,_=frame()
        b,_=frame(1,.1,dx=2)
        d=Detection(BOX,0,.9,a.stamp)
        for change in (dict(source="camera"),dict(epoch="other"),dict(session="other"),
                       dict(body="other"),dict(clock="wall")):
            with self.subTest(change=change):
                bad=replace(b,stamp=replace(b.stamp,**change))
                self.assertIsNone(align_detection(a,bad,d).measured_box)
        late=replace(b,stamp=replace(b.stamp,t=.6))
        self.assertIsNone(align_detection(a,late,d).measured_box)

    def test_repeated_texture_is_unknown(self):
        a,_=frame()
        b,_=frame(1,.1)
        image=b.gray.copy()
        image[16:28,36:48]=image[16:28,20:32]
        out=align_detection(a,GrayFrame(b.stamp,image),Detection(BOX,0,.9,a.stamp))
        self.assertEqual(out.reason,"ambiguous_match")

    def test_occlusion_reappearance_and_retirement(self):
        scene,a,_=seed_scene()
        identity=scene.snapshot()[0].object_id
        b,_=frame(1,.1,blank=True)
        self.assertEqual(scene.advance(b)[0].visibility,"unknown")
        c,_=frame(2,.2,dx=3)
        self.assertEqual(scene.advance(c)[0].object_id,identity)
        self.assertEqual(scene.snapshot()[0].visibility,"observed")
        gone,_=frame(3,2.3,blank=True)
        self.assertEqual(scene.advance(gone),())

    def test_relation_release_does_not_hide_object_or_overwrite_new_evidence(self):
        scene,a,rgb=seed_scene()
        identity=scene.snapshot()[0].object_id
        view=make_local_view(rgb,a.stamp,BOX,object_id=identity,encoder_key="test")
        scene.apply_detail(DetailResult(view,(),0.,((identity,"held"),)),a)
        b,rgb2=frame(1,.1)
        scene.advance(b)
        view2=make_local_view(rgb2,b.stamp,BOX,object_id=identity,encoder_key="test")
        scene.apply_detail(DetailResult(view2,(),.1,((identity,"not_held"),)),b)
        scene.apply_detail(DetailResult(view,(),.1,((identity,"held"),)),a)
        v=scene.snapshot()[0]
        self.assertEqual(v.visibility,"observed")
        self.assertEqual(v.relation.value,"not_held")
        self.assertEqual(v.relation.stamp,b.stamp)

    def test_late_category_uses_original_time_and_measured_current_position(self):
        scene,a,rgb=seed_scene()
        b,_=frame(1,.1,dx=4)
        scene.advance(b)
        view=make_local_view(rgb,a.stamp,BOX,encoder_key="test")
        scene.apply_detail(DetailResult(view,(((0.,0.,1.,1.),2,.9),),.1),a)
        v=scene.snapshot()[0]
        self.assertEqual(v.category.stamp,a.stamp)
        self.assertEqual(v.category.value[0],2)
        self.assertEqual(v.position.stamp,b.stamp)
        self.assertAlmostEqual(v.position.value[0],24/64)


class ConsumptionTests(unittest.TestCase):
    def test_real_rgb_changes_recognition_and_parent_mapping(self):
        scene,a,rgb=seed_scene()
        _,blue=pixels(category=2)
        view=make_local_view(blue,a.stamp,BOX,encoder_key="color")
        result=ColorConsumer()(view)
        scene.apply_detail(result,a)
        v=scene.snapshot()[0]
        self.assertEqual(v.category.value[0],2)
        np.testing.assert_allclose(v.position.value,BOX)
        # The ground-truth argument belongs solely to evaluation.
        before=copy.deepcopy(scene.snapshot())
        observation_error(scene.snapshot(),(Truth(BOX,7),),a.stamp)
        self.assertEqual(scene.snapshot(),before)

    def test_result_not_visible_before_available_at(self):
        policy=RecordingPolicy()
        consumer=ColorConsumer(.15)
        loop=AdaptiveLoop(policy,consumer,"color",DetailBudget(2,2*640*640))
        for i in range(3):
            f,rgb=frame(i,i/10)
            loop.tick(f,rgb)
        self.assertEqual(len(policy.seen[0]),0)
        self.assertEqual(len(policy.seen[1]),0)
        self.assertEqual(len(policy.seen[2]),1)
        self.assertEqual(policy.seen[2][0].category.stamp.t,0.)
        self.assertEqual(consumer.calls,1)

    def test_single_inflight_and_domain_change_drop_pending(self):
        policy=RecordingPolicy(once=False)
        loop=AdaptiveLoop(policy,ColorConsumer(.3),"color",DetailBudget(5,5*640*640))
        for i in range(3):
            f,rgb=frame(i,i/10)
            loop.tick(f,rgb)
        self.assertEqual(loop.budget.calls,1)
        f,rgb=frame(3,.3)
        f=replace(f,stamp=replace(f.stamp,epoch="new"))
        loop.begin_domain(f.stamp)
        out=loop.tick(f,rgb)
        self.assertEqual(out["objects"],())
        self.assertEqual(loop.budget.calls,2)

    def test_duplicate_success_and_failure_do_not_repeat_work(self):
        f,rgb=frame()
        policy=RecordingPolicy(once=False)
        loop=AdaptiveLoop(policy,ColorConsumer(),"color",DetailBudget(4,4*640*640))
        first=loop.tick(f,rgb)
        self.assertIs(first,loop.tick(f,rgb))
        self.assertEqual(len(policy.seen),1)
        self.assertEqual(loop.budget.calls,1)
        calls=[]
        def failed(view):
            calls.append(view)
            raise RuntimeError("record this failure")
        loop2=AdaptiveLoop(RecordingPolicy(False),failed,"color",DetailBudget(4,4*640*640))
        with self.assertRaises(RuntimeError):
            loop2.tick(f,rgb)
        self.assertEqual(loop2.tick(f,rgb)["error"],"RuntimeError")
        self.assertEqual(len(calls),1)
        self.assertEqual(loop2.budget.calls,1)

    def test_duplicate_rgb_changed_is_rejected(self):
        f,rgb=frame()
        loop=AdaptiveLoop(RecordingPolicy(),ColorConsumer(),"color",DetailBudget(1,640*640))
        loop.tick(f,rgb)
        changed=rgb.copy()
        changed[0,0,0]=1
        with self.assertRaises(ValueError):
            loop.tick(f,changed)

    def test_exact_cache_does_not_substitute_panorama_for_crop(self):
        f,rgb=frame()
        full=make_local_view(rgb,f.stamp,(0.,0.,1.,1.),encoder_key="color")
        local=make_local_view(rgb,f.stamp,BOX,encoder_key="color")
        replay=ExactReplay()
        replay.put(ColorConsumer()(full))
        self.assertEqual(replay(full).detections[0][1],0)
        with self.assertRaises(MissingCrop):
            replay(local)
        self.assertNotEqual(local_view_key(full),local_view_key(local))

    def test_native_adapter_uses_source_clock_including_queue_delay(self):
        class Model:
            def eval(self): return self
            def __call__(self,**inputs): return object()
        class Processor:
            def __call__(self,**kwargs):
                return {"pixel_values":torch.zeros(1,3,640,640)}
            def post_process_object_detection(self,*args,**kwargs):
                return [dict(boxes=torch.tensor([[0.,0.,12.,12.]]),
                             labels=torch.tensor([2]),scores=torch.tensor([.9]))]
        times=iter((.8,.9))
        f,rgb=frame()
        view=make_local_view(rgb,f.stamp,BOX,encoder_key="native")
        consumer=RTDetrConsumer(Processor(),Model(),device="cpu",encoder_key="native",
                                now=lambda:next(times))
        budget=DetailBudget(1,640*640)
        result=budget.execute(view,consumer)
        self.assertEqual(result.available_at,.9)
        self.assertEqual(result.view.parent_stamp.t,0.)
        self.assertEqual(budget.model_calls,1)

    def test_small_crop_pays_full_preprocess_and_failure_cost(self):
        f,rgb=frame()
        view=make_local_view(rgb,f.stamp,BOX,encoder_key="color")
        budget=DetailBudget(2,640*640)
        budget.execute(view,ColorConsumer())
        self.assertEqual(budget.pixels,409600)
        self.assertEqual(budget.input_pixels,144)
        self.assertFalse(budget.available())
        with self.assertRaises(ValueError):
            budget.execute(view,ColorConsumer())


class LearningTests(unittest.TestCase):
    def test_pixel_equivalent_actions_are_deduplicated(self):
        s=stamp()
        v=ObjectView("a","observed",Evidence((0.,0.,1.,1.),s,"actual"),None)
        actions=action_grid((v,replace(v,object_id="b")),s)
        self.assertEqual(len(actions),8) # four defer and four full, no scale duplicates
        self.assertTrue(all(a["roi"] is None and a["scale"] is None for a in actions if a["kind"]=="defer"))

    def test_prefix_causality_and_capture_once(self):
        torch.manual_seed(3)
        network=CausalValues()
        p1,p2=FocusPolicy(copy.deepcopy(network)),FocusPolicy(copy.deepcopy(network))
        a,_=frame()
        b,_=frame(1,.1)
        budget=DetailBudget(2,2*640*640)
        self.assertEqual(p1.step((),a.stamp,{}, {},budget),p2.step((),a.stamp,{}, {},budget))
        for key in p1.states:
            self.assertTrue(torch.equal(p1.states[key],p2.states[key]))
        p1.step((),a.stamp,{}, {None:{"urgency":9}},budget)
        self.assertEqual(p1.updates,1)
        # Different future observations cannot change the stored prefix state.
        saved=p1.states[None].clone()
        p2.step((),b.stamp,{}, {None:{"urgency":8}},budget)
        self.assertTrue(torch.equal(saved,p1.states[None]))

    def test_masked_targets_and_inputs_do_not_change_loss_or_gradient(self):
        torch.manual_seed(6)
        net=CausalValues()
        values=torch.ones(1,len(FEATURES))
        known=torch.ones_like(values,dtype=torch.bool)
        known[:,0]=False
        values[:,0]=float("nan")
        state=torch.zeros(1,net.hidden)
        pred,_=net(values,known,state)
        valid=torch.tensor([[True,True,False,False,True,True,False,False]])
        target=torch.tensor([[1.,.2,float("nan"),99.,-.2,.9,1e8,-1e8]])
        loss=value_loss(pred,target,valid)
        loss.backward()
        first=[p.grad.clone() for p in net.parameters()]
        net.zero_grad(set_to_none=True)
        values[:,0]=-1e20
        pred2,_=net(values,known,state)
        changed=target.clone()
        changed[~valid]=-9e15
        loss2=value_loss(pred2,changed,valid)
        loss2.backward()
        self.assertEqual(float(loss.detach()),float(loss2.detach()))
        for p,g in zip(net.parameters(),first):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(torch.equal(g,p.grad))
        self.assertGreater(float(net.cell.weight_ih.grad.abs().sum()),0)
        self.assertTrue((net.head.weight.grad[[0,1,4,5]].abs().sum(1)>0).all())
        self.assertTrue((net.head.weight.grad[[2,3,6,7]]==0).all())

    def test_fixed_horizon_can_distinguish_equal_immediate_crops(self):
        rows=records()
        action=dict(kind="full",object_id=None,roi=(0.,0.,1.,1.),delay=.1)
        baseline=counterfactual_rollout(rows,dict(kind="defer",delay=.5),ColorConsumer(.02),"color")
        short=counterfactual_rollout(rows,action,ColorConsumer(.02),"color")
        long=counterfactual_rollout(rows,dict(action,delay=.5),ColorConsumer(.02),"color")
        self.assertEqual(short.errors[0],long.errors[0])
        y,known=temporal_targets(baseline,[short,long],horizon_end=1.1)
        self.assertTrue(known.all())
        self.assertNotEqual(float(y[0]),float(y[1]))
        missing=replace(short,complete=False)
        _,valid=temporal_targets(baseline,[missing],horizon_end=1.1)
        self.assertFalse(valid[0])

    def test_four_arms_share_caps_and_all_labeled_timepoints(self):
        rows=records()
        torch.manual_seed(7)
        net=CausalValues()
        results=[]
        for arm in ("fixed","time","space","joint"):
            loop=AdaptiveLoop(FocusPolicy(copy.deepcopy(net),arm=arm),
                ColorConsumer(.02),"color",DetailBudget(3,3*640*640))
            r=evaluate(loop,rows)
            self.assertEqual(len(r.errors),len(rows))
            self.assertEqual(r.times,tuple(x.frame.stamp.t for x in rows))
            self.assertLessEqual(r.calls,3)
            self.assertEqual(r.preprocess_pixels,r.calls*409600)
            self.assertTrue(r.complete)
            results.append(r)
        self.assertEqual(results[0].calls,3)
        self.assertEqual(results[0].errors[0],1.) # first delayed observation still unavailable

    def test_real_optimizer_step_updates_recurrent_and_action_weights(self):
        torch.manual_seed(11)
        net=CausalValues()
        before={k:v.clone() for k,v in net.state_dict().items()}
        shape=(3,1,len(FEATURES))
        sample=dict(values=np.ones(shape,np.float32),known=np.ones(shape,bool),
            targets=np.tile(np.arange(8,dtype=np.float32)/8,(3,1,1)),valid=np.ones((3,1,8),bool))
        losses=train_sequences(net,[sample],steps=3,learning_rate=.01,seed=11)
        self.assertTrue(all(np.isfinite(losses)))
        self.assertFalse(torch.equal(before["cell.weight_ih"],net.cell.weight_ih))
        self.assertFalse(torch.equal(before["head.weight"],net.head.weight))


class DriverTests(unittest.TestCase):
    def test_sparse_coco_category_ids_are_explicitly_converted(self):
        self.assertEqual(len(COCO_TO_CLASS),80)
        self.assertEqual({k:COCO_TO_CLASS[k] for k in (1,23,52,70,40)},
                         {1:0,23:21,52:46,70:61,40:35})
        self.assertNotIn(12,COCO_TO_CLASS)

    def test_render_truth_never_changes_policy_pixels_or_observed_features(self):
        source=dict(image=dict(id=123,width=16,height=16),
                    annotations=[dict(bbox=[2,2,10,10],category_id=23)])
        rgb=np.random.default_rng(33).integers(0,256,(16,16,3),dtype=np.uint8)
        first=transformed_records(source,rgb,1)
        changed=copy.deepcopy(source)
        changed["annotations"][0]["category_id"]=70
        second=transformed_records(changed,rgb,1)
        self.assertEqual(len(first),90)
        for a,b in zip(first,second):
            np.testing.assert_array_equal(a.rgb,b.rgb)
            np.testing.assert_array_equal(a.frame.gray,b.frame.gray)
            self.assertEqual(a.features,b.features)
        self.assertEqual(first[0].truth[0].category,21)
        self.assertEqual(second[0].truth[0].category,61)
        self.assertEqual(first[45].truth,())
        self.assertGreater(len(first[60].truth),0)

    def test_track_birth_resets_remove_prebirth_history_from_training(self):
        torch.manual_seed(14)
        a,b=CausalValues(),None
        b=copy.deepcopy(a)
        shape=(3,1,len(FEATURES))
        reset=np.zeros((3,1),bool)
        reset[2]=True
        mask=np.zeros((3,1,8),bool)
        mask[2]=True
        example=dict(values=np.ones(shape,np.float32),known=np.ones(shape,bool),
            targets=np.ones((3,1,8),np.float32),valid=mask,resets=reset)
        altered=copy.deepcopy(example)
        altered["values"][:2]=9
        la=train_sequences(a,[example],steps=1,learning_rate=.001,seed=14)
        lb=train_sequences(b,[altered],steps=1,learning_rate=.001,seed=14)
        self.assertEqual(la,lb)
        for x,y in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(x,y))

    def test_training_collector_and_arm_masks_use_actual_crop_outcomes(self):
        rows=[]
        patch=np.random.default_rng(33).integers(70,220,(6,6),dtype=np.uint8)
        for i in range(90):
            gray=np.zeros((16,16),np.uint8)
            gray[5:11,5:11]=patch
            rgb=np.zeros((16,16,3),np.uint8)
            category=0 if i<24 else 2
            rgb[:,:,category]=gray
            s=stamp(i,i/30,width=16,height=16)
            rows.append(FrameRecord(GrayFrame(s,gray),rgb,(Truth((5/16,5/16,6/16,6/16),category),)))
        consumer=ColorConsumer(.01)
        example,receipt=collect_training_examples(rows,consumer,"color")
        self.assertIsNotNone(example)
        self.assertEqual(receipt["reason"],"collected")
        self.assertGreater(consumer.calls,6)
        self.assertGreater(receipt["supervised"],8)
        self.assertEqual(example["values"].shape[0],16)
        self.assertFalse(example["valid"][:-1].any())
        for arm in ("time","space","joint"):
            masked=mask_training_arm(example,arm)
            self.assertTrue(masked["valid"].any())
            np.testing.assert_array_equal(masked["values"],example["values"])
        temporal=mask_training_arm(example,"time")
        for i in range(temporal["valid"].shape[1]):
            if i!=temporal["scene_slot"]:
                self.assertFalse(temporal["valid"][:,i].any())
        spatial=mask_training_arm(example,"space")
        self.assertFalse(spatial["valid"][:,:,0].any())
        self.assertFalse(spatial["valid"][:,spatial["scene_slot"],2].any())



class IndependentReviewRegressions(unittest.TestCase):
    def test_scoring_is_invariant_to_both_set_permutations(self):
        import itertools
        s=stamp()
        boxes=[(0.,0.,.4,1.),(.2,0.,.4,1.)]
        predictions=[(.05,0.,.4,1.),(0.,0.,.25,1.)]
        truth=[Truth(b,0) for b in boxes]
        views=[ObjectView(str(i),"observed",Evidence(b,s,"measured"),
                         Evidence((0,.9),s,"native")) for i,b in enumerate(predictions)]
        values=[]
        for gt in itertools.permutations(truth):
            for pred in itertools.permutations(views):
                values.append(observation_error(pred,gt,s))
        for value in values:
            self.assertAlmostEqual(value[0],.23011363636363635)
            self.assertEqual(value[1],0.)
        self.assertTrue(all(np.allclose(v,values[0]) for v in values))

    def test_batch_identity_assignment_is_permutation_invariant(self):
        import itertools
        f,rgb=frame()
        boxes=[(0.,0.,.4,1.),(.2,0.,.4,1.)]
        predictions=[((.05,0.,.4,1.),10,.9),((0.,0.,.25,1.),20,.9)]
        initial=[]
        for i,b in enumerate(boxes):
            d=Detection(b,i,.9,f.stamp)
            initial.append(align_detection(f,f,d))
        states=[]
        for order in itertools.permutations(predictions):
            scene=ObjectState()
            scene.advance(f,initial)
            full=make_local_view(rgb,f.stamp,(0.,0.,1.,1.),encoder_key="test")
            scene.apply_detail(DetailResult(full,tuple(order),0.),f)
            states.append(sorted((v.object_id,v.position.value,v.category.value[0]) for v in scene.snapshot()))
        self.assertEqual(states[0],states[1])
        self.assertEqual([x[2] for x in states[0]],[20,10])

    def test_geometrically_indistinguishable_assignment_remains_unknown(self):
        box=(.1,.1,.2,.2)
        pairs,ambiguous=match_boxes([box,box],[box])
        self.assertEqual(pairs,[])
        self.assertEqual(ambiguous,{0,1})

    def test_three_indistinguishable_rows_cannot_leave_a_spurious_new_track(self):
        import itertools
        box=(.2,.2,.3,.3)
        pairs,ambiguous=match_boxes([box,box,box],[box])
        self.assertEqual(pairs,[])
        self.assertEqual(ambiguous,{0,1,2})
        f,rgb=frame()
        old=Detection(box,9,.9,f.stamp)
        for order in itertools.permutations((1,2,3)):
            scene=ObjectState()
            scene.advance(f,[align_detection(f,f,old)])
            view=make_local_view(rgb,f.stamp,(0.,0.,1.,1.),encoder_key="test")
            scene.apply_detail(DetailResult(view,tuple((box,k,.9) for k in order),0.),f)
            self.assertEqual(len(scene.snapshot()),1)
            self.assertEqual(scene.snapshot()[0].category.value[0],9)
        # The same indistinguishability applies when prediction and GT sides exchange.
        s=f.stamp
        truth=(Truth(box,0),)
        views=[ObjectView(str(i),"observed",Evidence(box,s,"measured"),
                         Evidence((i,.9),s,"native")) for i in (0,1,2)]
        values=[observation_error(v,truth,s) for v in itertools.permutations(views)]
        self.assertTrue(all(v==values[0] for v in values))

    def test_old_domain_cannot_reset_scene_policy_due_or_budget(self):
        policy=FocusPolicy(CausalValues(),arm="fixed")
        loop=AdaptiveLoop(policy,ColorConsumer(),"color",DetailBudget(4,4*640*640))
        a,rgb=frame(1,1.)
        loop.tick(a,rgb)
        b=GrayFrame(replace(a.stamp,epoch="epoch2",seq=0,t=2.),a.gray.copy())
        with self.assertRaises(ValueError):
            loop.tick(b,rgb)
        loop.begin_domain(b.stamp)
        loop.tick(b,rgb)
        state=copy.deepcopy(loop.scene.snapshot())
        hidden={k:v.clone() for k,v in policy.states.items()}
        due,updates,calls=policy.next_due,policy.updates,loop.budget.calls
        late=GrayFrame(replace(a.stamp,seq=2,t=1.5),a.gray.copy())
        with self.assertRaises(ValueError):
            loop.tick(late,rgb)
        with self.assertRaises(ValueError):
            policy.step((),late.stamp,{}, {},loop.budget)
        with self.assertRaises(ValueError):
            loop.begin_domain(late.stamp)
        self.assertEqual(loop.scene.snapshot(),state)
        self.assertEqual((policy.next_due,policy.updates,loop.budget.calls),(due,updates,calls))
        for k,v in hidden.items():
            self.assertTrue(torch.equal(v,policy.states[k]))

    def test_two_tracks_cannot_claim_one_remaining_patch(self):
        patch=np.random.default_rng(19).integers(20,240,(8,8),dtype=np.uint8)
        old=np.zeros((64,64),np.uint8)
        old[20:28,12:20]=patch
        old[20:28,36:44]=patch
        a=GrayFrame(stamp(),old)
        detections=[Detection((x/64,20/64,8/64,8/64),0,.9,a.stamp) for x in (12,36)]
        scene=ObjectState()
        scene.advance(a,[align_detection(a,a,d) for d in detections])
        new=np.zeros_like(old)
        new[20:28,24:32]=patch
        b=GrayFrame(stamp(1,.1),new)
        views=scene.advance(b)
        self.assertEqual(len(views),2)
        self.assertTrue(all(v.visibility=="unknown" for v in views))
        self.assertTrue(all(v.position.stamp==a.stamp for v in views))

    def test_distinguishable_overlapping_targets_remain_observed(self):
        gray=np.random.default_rng(29).integers(0,256,(64,64),dtype=np.uint8)
        a=GrayFrame(stamp(),gray)
        boxes=[(12/64,12/64,20/64,20/64),(20/64,20/64,20/64,20/64)]
        scene=ObjectState()
        scene.advance(a,[align_detection(a,a,Detection(b,i,.9,a.stamp)) for i,b in enumerate(boxes)])
        shifted=np.roll(gray,2,axis=1)
        b=GrayFrame(stamp(1,.1),shifted)
        views=scene.advance(b)
        self.assertEqual(len(views),2)
        self.assertTrue(all(v.visibility=="observed" for v in views))
        self.assertEqual(len({v.position.value for v in views}),2)



class LiveScheduleTests(unittest.TestCase):
    def test_slow_recognition_drops_obsolete_frames_and_counts_actual_work(self):
        class Clock:
            t=10.
            def now(self):return self.t
            def sleep(self,seconds):self.t+=seconds
        clock=Clock()
        rows=[]
        for i in range(90):
            f,rgb=frame(i,i/30)
            rows.append(FrameRecord(f,rgb,None))
        base=ColorConsumer()
        def consumer(view):
            result=base(view)
            clock.t+=.08
            return replace(result,available_at=clock.now())
        net=CausalValues()
        out=run_visual_schedule(rows,net,consumer,"color",start=10.,stop=10.4,
                                clock=clock.now,sleep=clock.sleep)
        self.assertEqual(out["expected_frames"],12)
        self.assertGreater(out["dropped_frames"],0)
        self.assertEqual(out["processed_frames"],out["policy_updates"])
        self.assertEqual(out["detail_calls"],base.calls)
        self.assertLessEqual(out["detail_calls"],6)
        self.assertEqual(out["preprocess_pixels"],base.calls*409600)
        self.assertFalse(out["sensor_active"])
        self.assertFalse(out["cache_used"])
        self.assertGreaterEqual(out["finished_at"],10.4)
        self.assertEqual(len({x["index"] for x in out["timings"]}),out["processed_frames"])

    def test_absolute_clock_does_not_make_task_arrive_early(self):
        class Receiver:
            def step(self,views,stamp,relevance,features,budget,busy):
                self.relevance=relevance
        receiver=Receiver()
        task=TaskInputs(receiver)
        task.task_at=10.8
        view=ObjectView("person","observed",Evidence(BOX,stamp(1,10.5),"measured"),
                        Evidence((0,.9),stamp(1,10.5),"native"))
        budget=DetailBudget(1,640*640)
        task.step((view,),stamp(1,10.5),{}, {},budget)
        self.assertEqual(receiver.relevance,{})
        task.step((view,),stamp(2,10.9),{}, {},budget)
        self.assertEqual(receiver.relevance,{"person":1.})


class NCCVectorizationTests(unittest.TestCase):
    """Original scalar candidates remain the oracle; no learned model is used."""
    @staticmethod
    def scalar_candidates(template, norm, gray, xs, ys):
        h, w = template.shape
        result = []
        for cy in ys:
            for cx in xs:
                patch = gray[cy:cy+h, cx:cx+w].astype(np.float32)
                patch -= patch.mean()
                denominator = norm * float(np.linalg.norm(patch))
                score = float(np.sum(template * patch) / denominator) if denominator > 1e-5 else -1.
                result.append((score, cx, cy))
        return result

    def compare(self, a, b, box, **options):
        import loop
        from unittest.mock import patch
        sa=stamp(0,0.,width=a.shape[1],height=a.shape[0])
        sb=replace(sa,seq=1,t=.1)
        source,current=GrayFrame(sa,a),GrayFrame(sb,b)
        detection=Detection(box,0,.9,sa)
        actual=align_detection(source,current,detection,**options)
        with patch.object(loop,'_ncc_candidates',self.scalar_candidates):
            expected=align_detection(source,current,detection,**options)
        self.assertEqual(actual,expected)
        return actual

    def test_random_translations_sizes_and_edges_exact(self):
        rng=np.random.default_rng(8821)
        for side,size,x,y in ((16,6,0,0),(32,7,25,25),(64,12,20,16),
                              (96,31,0,40),(128,64,32,32),(320,128,96,96)):
            with self.subTest(side=side,size=size):
                a=rng.integers(0,256,(side,side),dtype=np.uint8)
                b=rng.integers(0,256,(side,side),dtype=np.uint8)
                nx=min(side-size,x+3); ny=max(0,y-2)
                b[ny:ny+size,nx:nx+size]=a[y:y+size,x:x+size]
                self.compare(a,b,(x/side,y/side,size/side,size/side))

    def test_equal_peaks_keep_reverse_tuple_tie_and_ambiguity(self):
        rng=np.random.default_rng(73)
        a=np.zeros((96,96),np.uint8); a[40:48,40:48]=rng.integers(0,256,(8,8),dtype=np.uint8)
        b=a.copy();b[40:48,54:62]=a[40:48,40:48];b[54:62,40:48]=a[40:48,40:48]
        box=(40/96,40/96,8/96,8/96)
        self.assertEqual(self.compare(a,b,box).reason,'ambiguous_match')
        v=self.compare(a,b,box,ambiguity_margin=0.)
        self.assertEqual(v.measured_box,(54/96,40/96,8/96,8/96))

    def test_exact_similarity_and_competitor_margin_boundaries(self):
        import loop
        rng=np.random.default_rng(934)
        a=rng.integers(0,256,(64,64),dtype=np.uint8);b=rng.integers(0,256,(64,64),dtype=np.uint8)
        b[16:28,23:35]=np.clip(a[16:28,20:32].astype(int)+rng.integers(-20,21,(12,12)),0,255).astype(np.uint8)
        template=a[16:28,20:32].astype(np.float32);template-=template.mean()
        candidates=self.scalar_candidates(template,float(np.linalg.norm(template)),b,range(4,37),range(0,33))
        candidates.sort(reverse=True);score,x,y=candidates[0]
        rival=max(s for s,cx,cy in candidates if abs(cx-x)>2 or abs(cy-y)>2)
        for threshold in (float(np.nextafter(score,-np.inf)),score,float(np.nextafter(score,np.inf)),.85):
            self.compare(a,b,BOX,similarity=threshold)
        for margin in (float(np.nextafter(score-rival,-np.inf)),score-rival,float(np.nextafter(score-rival,np.inf)),.07):
            self.compare(a,b,BOX,ambiguity_margin=margin)

    def test_constant_low_texture_small_and_full_patch(self):
        for side,size,value in ((16,5,127),(32,12,0),(64,12,255),(320,320,255)):
            a=np.full((side,side),value,np.uint8);b=a.copy()
            self.compare(a,b,(0.,0.,size/side,size/side))
            if size>=6:
                a[0,0]=254 if value==255 else 1
                self.compare(a,b,(0.,0.,size/side,size/side))
        rng=np.random.default_rng(12);a=rng.integers(0,256,(64,64),dtype=np.uint8)
        self.compare(a,a.copy(),BOX,radius=0)
        self.compare(a,a.copy(),BOX,radius=-1)

    def test_dispatch_boundary_and_signed_brightness(self):
        rng=np.random.default_rng(482)
        # Power-of-two coordinates make the three areas exactly 1023/1024/1025.
        for h,w in ((31,33),(32,32),(25,41)):
            a=rng.integers(0,256,(128,128),dtype=np.uint8)
            translated=np.roll(np.roll(a,2,axis=1),1,axis=0)
            box=(24/128,24/128,w/128,h/128)
            for offset in (-255,-30,0,30,255):
                with self.subTest(area=h*w,offset=offset):
                    b=np.clip(translated.astype(int)+offset,0,255).astype(np.uint8)
                    self.compare(a,b,box)
        a=np.full((64,64),128,np.uint8);a[20,24]=129
        for offset in (-1,1):
            self.compare(a,(a.astype(int)+offset).astype(np.uint8),BOX)

    def test_block_size_does_not_change_decision(self):
        import loop
        from unittest.mock import patch
        rng=np.random.default_rng(62);a=rng.integers(0,256,(64,64),dtype=np.uint8);b=np.roll(a,2,axis=1)
        expected=self.compare(a,b,BOX)
        with patch.object(loop,'_NCC_BLOCK_ELEMENTS',144):
            self.assertEqual(self.compare(a,b,BOX),expected)
        self.assertLessEqual(loop._NCC_BLOCK_ELEMENTS*9,16*1024*1024)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

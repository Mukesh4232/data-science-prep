"""Rebuild the archived final benchmark from its original generator and later revisions."""
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
REVISIONS = [(('dataset_id',), 'commonsense_triplets_candidate_v4_1'),
 (('families', 0, 'conditions', 'G', 'goal'), 'buy bottled water from the petrol station'),
 (('families', 0, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 0, 'conditions', 'G', 'rubric'),
  'She can walk to the open petrol station to buy water without bringing her car.'),
 (('families', 0, 'conditions', 'C', 'context'),
  'Her car is already parked at the petrol station, and she has its keys and can access it.'),
 (('families', 0, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 0, 'conditions', 'C', 'rubric'),
  'Walking there can achieve the goal because her car is at the station and she can access it to refuel.'),
 (('families', 1, 'conditions', 'G', 'goal'), 'buy a stamp from the post office'),
 (('families', 1, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 1, 'conditions', 'G', 'rubric'),
  'The post office sells stamps, and he does not need to carry the parcel to buy one.'),
 (('families', 1, 'conditions', 'C', 'context'),
  'The parcel is already held by the post-office clerk for Leo. It is correctly addressed, labelled, and has '
  'fully paid postage accepted by the post office.'),
 (('families', 1, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 1, 'conditions', 'C', 'rubric'),
  'The clerk already has the correctly addressed and fully paid parcel, so Leo can complete the posting '
  'without carrying it himself.'),
 (('families', 2, 'conditions', 'G', 'goal'), 'buy washing detergent at the laundrette'),
 (('families', 2, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 2, 'conditions', 'G', 'rubric'),
  'The laundrette sells detergent, which does not require bringing her clothes.'),
 (('families', 2, 'conditions', 'C', 'context'),
  'Her clothes are already inside a labelled bag at the laundrette and staff will give them to her.'),
 (('families', 2, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 2, 'conditions', 'C', 'rubric'),
  'Her clothes are available at the laundrette, so she can wash them there.'),
 (('families', 3, 'conditions', 'C', 'context'),
  "Ben's accepted identification was submitted to the service desk earlier. Staff confirm that they have it "
  "and can use it for today's identification check."),
 (('families', 3, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 3, 'conditions', 'C', 'rubric'),
  'The service desk already holds his accepted identification and can use it for the check, so he need not '
  'carry another copy.'),
 (('families', 4, 'conditions', 'G', 'goal'), 'buy a bicycle lock'),
 (('families', 4, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 4, 'conditions', 'G', 'rubric'),
  'The shop sells bicycle locks, so Nora can buy one without transporting her bicycle.'),
 (('families', 4, 'conditions', 'C', 'context'),
  'Her bicycle was dropped off earlier and is waiting inside the repair shop.'),
 (('families', 4, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 4, 'conditions', 'C', 'rubric'),
  'The bicycle is already at the shop and can have its puncture repaired.'),
 (('families', 5, 'conditions', 'G', 'goal'), 'buy a bag of dog food'),
 (('families', 5, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 5, 'conditions', 'G', 'rubric'),
  'The clinic sells pet food, so Omar does not need to bring his dog to buy it.'),
 (('families', 5, 'conditions', 'C', 'context'),
  'His dog is waiting in the veterinary clinic with a member of staff, ready for its booked vaccination.'),
 (('families', 5, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 5, 'conditions', 'C', 'rubric'),
  'His dog is at the clinic and can receive the scheduled vaccination.'),
 (('families', 6, 'conditions', 'G', 'goal'), 'buy a notebook from the print shop'),
 (('families', 6, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 6, 'conditions', 'G', 'rubric'),
  'The shop sells notebooks; printing access is irrelevant to buying one.'),
 (('families', 6, 'conditions', 'C', 'context'),
  'Her report has been emailed to the print shop and staff confirm they can access the file.'),
 (('families', 6, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 6, 'conditions', 'C', 'rubric'),
  'The shop can access the report and print it even though Priya brings no physical document.'),
 (('families', 7, 'conditions', 'G', 'goal'), 'buy a new pair of shoes'),
 (('families', 7, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 7, 'conditions', 'G', 'rubric'),
  'The shop stocks shoes; Sam can purchase a new pair without bringing the defective pair.'),
 (('families', 7, 'conditions', 'C', 'context'),
  'The defective shoes are already stored at the shop counter for Sam, and the shop has confirmed the '
  'exchange is authorised.'),
 (('families', 7, 'conditions', 'C', 'rubric'),
  'The shop has both the defective shoes and authorisation to exchange them.'),
 (('families', 8, 'conditions', 'G', 'goal'), 'repair a cracked torch lens'),
 (('families', 8, 'conditions', 'G', 'expected'), 'NO'),
 (('families', 8, 'conditions', 'G', 'rubric'),
  'Installing working batteries does not repair the cracked lens.'),
 (('families', 14, 'conditions', 'G', 'goal'), 'change the train’s published departure time'),
 (('families', 14, 'conditions', 'G', 'expected'), 'NO'),
 (('families', 14, 'conditions', 'G', 'rubric'),
  'Buying a valid ticket does not change the train’s published departure time.'),
 (('families', 16, 'assumptions'),
  'There are no security restrictions, and opening the window allows outdoor air to circulate into the '
  'room.'),
 (('families', 16, 'conditions', 'A', 'rubric'),
  'With airflow through the open window, cooler outside air can help lower the room temperature.'),
 (('families', 16, 'conditions', 'C', 'rubric'),
  'With airflow through the open window, hotter outside air does not provide a way to cool the room.'),
 (('families', 17, 'assumptions'),
  'There are no refilling points on the trail; Max has no tea or equipment to heat water.'),
 (('families', 17, 'conditions', 'G', 'rubric'),
  'Carrying only safe drinking water, without tea or heating equipment, does not provide hot tea.'),
 (('families', 20, 'assumptions'),
  'She boards it in the correct direction and the bus operates as described. Route 8 is a local route '
  'serving the town library but does not serve the airport outside town.'),
 (('families', 20, 'conditions', 'G', 'rubric'),
  'The stated route does not serve the airport, so taking this bus alone will not reach it.'),
 (('families', 21, 'conditions', 'G', 'goal'), 'access the publicly available online library catalogue'),
 (('families', 21, 'conditions', 'G', 'expected'), 'YES'),
 (('families', 21, 'conditions', 'G', 'rubric'),
  'Working Wi-Fi permits access to the publicly available catalogue on the operational website.'),
 (('families', 25, 'assumptions'),
  'The sending service works and the flyer shows a valid, deliverable address; its owner is not necessarily '
  'known.'),
 (('families', 25, 'conditions', 'G', 'rubric'),
  'The address is valid and deliverable, so sending a message to it is feasible without knowing who owns '
  'it.'),
 (('families', 27, 'conditions', 'C', 'context'),
  'The USB cable is verified to support data transfer, and both devices permit file transfer over USB.'),
 (('families', 27, 'conditions', 'C', 'expected'), 'YES'),
 (('families', 27, 'conditions', 'C', 'rubric'),
  'The confirmed data-capable cable and enabled devices permit a file transfer.'),
 (('families', 31, 'conditions', 'A', 'goal'), 'submit the parcel for dispatch to the intended recipient'),
 (('families', 31, 'conditions', 'A', 'rubric'),
  'Without verified addressing and postage, the clerk may not accept the parcel for dispatch.'),
 (('families', 31, 'conditions', 'C', 'goal'), 'submit the parcel for dispatch to the intended recipient'),
 (('families', 31, 'conditions', 'C', 'rubric'),
  'A correctly addressed parcel with accepted paid postage can be submitted to the clerk for dispatch; '
  'delivery itself is not guaranteed.'),
 (('families', 39, 'plan'), 'Kim gets into a taxi at 5:00 pm to travel to a concert hall.'),
 (('families', 39, 'assumptions'), 'The taxi is available at 5:00 pm and can make the journey.'),
 (('families', 39, 'conditions', 'G', 'goal'), 'begin travelling to the concert hall by taxi at 5:00 pm'),
 (('families', 39, 'conditions', 'G', 'rubric'),
  'Getting into the available taxi at 5:00 pm starts the journey, regardless of how long it takes.'),
 (('families', 39, 'conditions', 'C', 'context'),
  'The confirmed door-to-door journey time, including traffic, is 25 minutes.'),
 (('families', 39, 'conditions', 'C', 'rubric'),
  'Leaving at 5:00 pm with a confirmed 25-minute journey permits arrival before 6:00 pm.'),
 (('revision_note',),
  'Researcher review candidate. Do not use for final API collection until human sign-off and freeze.')]

def main():
    runpy.run_path(str(HERE / "build_dataset.py"))
    working = HERE / "scenarios.json"
    dataset = json.loads(working.read_text(encoding="utf-8"))
    for path, value in REVISIONS:
        node = dataset
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    payload = (json.dumps(dataset, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != "f5dd78696e34cb5538383b876c92476a73986ccd960e219380d6ad063dc2cc45":
        raise ValueError("Rebuilt benchmark differs from the archived experiment input")
    frozen = HERE / "frozen" / "scenarios_final_v1.json"
    frozen.parent.mkdir(exist_ok=True)
    frozen.write_bytes(payload)
    working.write_bytes(payload)
    print("Verified final benchmark", digest)

if __name__ == "__main__":
    main()

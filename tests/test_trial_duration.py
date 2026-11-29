import pytest
from ai_kart_wii import main as cli

@pytest.mark.parametrize('options,expected', [([],0),(['--seconds','0'],0),(['--seconds','300'],300),(['--seconds','15'],15)])
def test_trial_duration(monkeypatch, options, expected):
    monkeypatch.setattr(cli,'setup_logging',lambda *a: None)
    monkeypatch.setattr(cli,'cmd_trial_drive',lambda cfg,args: args.seconds)
    assert cli.main(['trial-drive',*options])==expected

@pytest.mark.parametrize('value',['-1','1','inf','nan'])
def test_invalid_duration(value):
    with pytest.raises(SystemExit) as exc:
        cli.main(['trial-drive','--seconds',value])
    assert exc.value.code==2
